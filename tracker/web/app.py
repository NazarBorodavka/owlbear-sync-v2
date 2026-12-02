"""Flask application: REST API for calibration, live tokens, and token
naming; serves the dashboard and the Owlbear Rodeo extension's static
files.

Deliberately thin. The actual tracking logic lives in tracker.runtime
and tracker.vision -- this module's job is translating HTTP requests
into calls on a TrackerRuntime instance and JSON-encoding the result,
not implementing anything itself. That split is what v1's single
3000-line app.py did not have.
"""
import base64
import os
import threading
import time

import numpy as np
from flask import Flask, Response, current_app, jsonify, request, send_from_directory
from flask_httpauth import HTTPBasicAuth

from ..runtime import TrackerRuntime, _bgr_to_gray
from ..names import NameStore
from ..settings import SettingsStore, redact

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTENSION_DIR = os.path.join(os.path.dirname(BASE_DIR), "extension")

auth = HTTPBasicAuth()


def _cv2_threads():
    """OpenCV's thread count, or None if cv2 is unavailable."""
    try:
        import cv2
        return cv2.getNumThreads()
    except Exception:
        return None


def create_app(data_dir=None, users=None):
    """Flask application factory, not a module-level singleton.

    This is what actually makes "each calibration stage independently
    rerunnable and persisted" testable: a module-level `app = Flask(...)`
    built once at import time forces every test to share ONE
    TrackerRuntime/NameStore for the whole process, with no clean way to
    reset between tests -- found directly while writing
    tests/test_app.py, where a module-reload trick to work around that
    silently returned Python's CACHED package attribute instead of a
    fresh module (a genuine `from package import submodule` gotcha: it
    resolves via getattr on the already-imported package before ever
    re-checking sys.modules). The factory pattern sidesteps that
    entirely -- every call gets a genuinely fresh app, runtime and
    name store.

    data_dir defaults to TRACKER_DATA_DIR or ./data, read at CALL time
    (not import time), so it is no longer fixed the moment this module
    is first imported.
    """
    data_dir = data_dir or os.environ.get(
        "TRACKER_DATA_DIR", os.path.join(BASE_DIR, "data"))
    calibration_dir = os.path.join(data_dir, "calibration")
    names_path = os.path.join(data_dir, "names.json")
    os.makedirs(data_dir, exist_ok=True)

    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.runtime = TrackerRuntime(calibration_dir)
    app.names = NameStore(names_path)
    app.settings = SettingsStore(os.path.join(data_dir, "settings.json"))
    app.extension_users = users or {
        os.environ.get("TRACKER_USER", "admin"):
        os.environ.get("TRACKER_PASSWORD", "admin")}

    # Restore the motion-tracking setting before anything builds a
    # pipeline, so an autostarting camera comes up with the operator's
    # choice rather than the default and then silently changing.
    saved_motion = app.settings.get("motion_track")
    if saved_motion is not None:
        app.runtime.motion_track = bool(saved_motion)

    _register_routes(app)
    _maybe_autostart_camera(app)
    return app


def camera_url_for(app):
    """The configured camera URL and where it came from.

    TRACKER_CAMERA_URL wins over the remembered one: it is declarative
    config from compose, so what the compose file says should be what
    runs, and an operator who once typed a different URL into the
    dashboard should not silently override the deployment's own setting.
    """
    env_url = os.environ.get("TRACKER_CAMERA_URL")
    if env_url:
        return env_url, "env"
    saved = app.settings.get("camera_url")
    if saved:
        return saved, "saved"
    return None, None


def _maybe_autostart_camera(app):
    """Starts capture at boot so a restart does not need a human.

    Without this the camera URL lived only in memory, so every ZimaOS
    reboot or app update left the tracker idle until someone opened the
    dashboard and retyped it -- on an appliance, indistinguishable from
    being broken.

    Every failure here is deliberately non-fatal. On a first deploy there
    is no play-area calibration yet, so there is legitimately nothing to
    start; and at boot the camera may simply not be up yet (it is a
    separate device on the network that may be slower to boot than the
    host). Neither is a reason to refuse to serve the dashboard -- which
    is the only place the operator can go to fix it.
    """
    if os.environ.get("TRACKER_AUTOSTART", "1").lower() in ("0", "false", "no"):
        return
    url, source = camera_url_for(app)
    if not url:
        return

    def _attempt():
        try:
            app.runtime.start(url)
            app.logger.info("camera auto-started from %s config: %s",
                            source, redact(url))
        except Exception as e:
            app.logger.warning(
                "camera auto-start failed (%s: %s) -- the dashboard is "
                "still available; fix the camera and press Start there",
                type(e).__name__, e)

    # On a BACKGROUND thread, because opening an RTSP stream blocks until
    # it connects or FFmpeg times out, and that timeout is 30s per
    # attempt. Doing this inline meant an unreachable camera -- switched
    # off, or moved to a new IP -- stopped the web server from binding at
    # all: measured, the dashboard never served within 70s. That is the
    # worst possible failure for an appliance, because the dashboard is
    # the only place the operator can go to correct the URL, and with
    # restart: unless-stopped it would loop forever.
    #
    # Daemon so a never-connecting attempt cannot hold up interpreter
    # exit either.
    threading.Thread(target=_attempt, name="camera-autostart",
                     daemon=True).start()



@auth.verify_password
def verify_password(username, password):
    return username if current_app.extension_users.get(username) == password else None


def _register_routes(app):
    # -----------------------------------------------------------------
    # Dashboard + static assets
    # -----------------------------------------------------------------
    @app.route("/")
    def index():
        return send_from_directory(app.template_folder, "index.html")

    @app.route("/extension/<path:filename>")
    def extension_files(filename):
        """Serves the Owlbear Rodeo extension from the SAME origin as the
        API it calls, so the extension's fetch() calls need no CORS
        configuration -- the manifest URL given to Owlbear Rodeo is just
        this tracker's own /extension/manifest.json."""
        resp = send_from_directory(EXTENSION_DIR, filename)
        # no-STORE, not merely no-cache.
        #
        # no-cache was already being sent and a hard refresh still served
        # an old main.js: the panel is an iframe inside Owlbear, and
        # something on that path was handing back a stored copy without
        # revalidating. no-cache is permission to keep a copy provided it
        # is checked; no-store is instruction not to keep one.
        #
        # The cost is re-fetching ~100KB when the panel opens, over a
        # LAN. The alternative cost is measured in debugging sessions:
        # a tab running JS from several deploys ago looks exactly like a
        # fix that did not work, and has already sent this project after
        # two phantom causes.
        resp.headers["Cache-Control"] = "no-store, max-age=0"
        return resp

    @app.route("/api/version")
    def api_version():
        """Public so "did my update actually deploy" is answerable without
        logging in. The Dockerfile accepts these as build args and the CI
        workflow fills them from the run number and commit; a local run
        reports the dev/local/unknown defaults.

        Also reports the codebook fingerprint, because that is the one
        thing that must match the PHYSICAL markers on the table -- if a
        build ever ships a different codebook, the printed markers need
        reprinting, and this is where that becomes visible.
        """
        from ..vision.codebook import codebook_metadata
        meta = codebook_metadata()
        return jsonify({
            "version": os.environ.get("BUILD_VERSION", "dev"),
            "branch": os.environ.get("BUILD_BRANCH", "local"),
            "commit": os.environ.get("BUILD_COMMIT", "unknown"),
            "codebook": {
                "n_chips": meta["n_chips"],
                "n_ids": meta["n_ids"],
                "worst_crosscorrelation": meta["worst_pairwise_crosscorrelation"],
            },
            # How much CPU this process can actually see, and how much of
            # it OpenCV will use. Reserving cores for the container is one
            # of the few levers left on frame time, and without this
            # there is no way to confirm the reservation arrived -- a
            # container limited to two cores looks exactly like a slow
            # machine from the outside. Measured: the rectify stage scales
            # 3.6x from one core to eight, so this number matters.
            "cpu": {
                "cores_visible": os.cpu_count(),
                "cv2_threads": _cv2_threads(),
            },
        })

    # -----------------------------------------------------------------
    # Live video + tokens
    # -----------------------------------------------------------------
    # Longest a long-poll may block. Has to be short enough that a
    # client which has gone away does not keep a thread parked for ages,
    # and long enough that a camera sitting idle does not turn the
    # "stream" back into a busy poll. 10s is ~100 idle frames' worth.
    TOKENS_WAIT_MAX_S = 10.0

    @app.route("/api/tokens")
    def api_tokens():
        """Positions in millimetres relative to the calibrated play-area
        origin, plus the play area's own size, so a consumer can convert
        to its own grid without knowing anything about the camera.

        Two modes, and the plain one is unchanged so the dashboard and
        anything else polling it keep working:

          GET /api/tokens                     -> answer immediately
          GET /api/tokens?since=N&wait=2.5    -> block until frame_seq > N

        The waiting form is what the Owlbear extension uses. A fixed poll
        interval cannot be right: faster than the frame rate and most
        requests return a frame already seen, slower and every reading is
        stale, and near the frame period the two beat together so the age
        of the data swings across a whole interval -- which is visible as
        irregular, lurching token movement. Blocking until a frame
        actually exists costs one request per frame and removes the guess.
        """
        since = request.args.get("since")
        wait = request.args.get("wait")
        if wait is not None:
            try:
                wait_s = min(float(wait), TOKENS_WAIT_MAX_S)
                since_n = int(since) if since is not None else -1
            except (TypeError, ValueError):
                return jsonify({"error": "since must be an integer and "
                                         "wait a number of seconds"}), 400
            app.runtime.wait_for_frame(since_n, wait_s)
        out = app.runtime.latest()
        out["tokens"] = [
            {**t, "name": app.names.get(t["marker_id"])}
            for t in out["tokens"]
        ]
        return jsonify(out)

    @app.route("/video_feed")
    @auth.login_required
    def video_feed():
        """?view=rect|raw  &overlay=0|1

        rect is the rectified image the tracker actually works on; raw is
        the full camera field of view, which is what you need to judge
        whether the play-area crop itself is right -- seeing only the
        cropped result hides exactly that.
        """
        view = "raw" if request.args.get("view") == "raw" else "rect"
        overlay = request.args.get("overlay", "1") != "0"

        def gen():
            while True:
                jpg = app.runtime.latest_frame_jpeg(view=view, overlay=overlay)
                if jpg is not None:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                time.sleep(1.0 / 10.0)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    # -----------------------------------------------------------------
    # Token naming (persistent, shared with the extension via /api/tokens)
    # -----------------------------------------------------------------
    @app.route("/api/names", methods=["GET"])
    @auth.login_required
    def get_names():
        return jsonify(app.names.all())

    @app.route("/api/names/<int:marker_id>", methods=["PUT"])
    @auth.login_required
    def set_name(marker_id):
        data = request.json or {}
        app.names.set(marker_id, data.get("name"))
        return jsonify({"marker_id": marker_id, "name": app.names.get(marker_id)})

    # -----------------------------------------------------------------
    # Calibration: status
    # -----------------------------------------------------------------
    @app.route("/api/calibration/status")
    @auth.login_required
    def calibration_status():
        return jsonify(app.runtime.session.status())

    # -----------------------------------------------------------------
    # Calibration: lens
    # -----------------------------------------------------------------
    @app.route("/api/calibration/lens/capture", methods=["POST"])
    @auth.login_required
    def capture_chessboard():
        """Grab ONE full-resolution frame for lens calibration, server-side.

        The dashboard used to build these itself by drawing the preview
        <img> onto a canvas. That preview is downscaled to PREVIEW_W=960
        before it ever leaves the server, so every lens calibration was
        being fitted to a quarter-scale JPEG and then applied to the
        3840x2160 frames the tracker actually rectifies. Measured on this
        rig: 0.436px RMS at 960, i.e. ~1.74px at full scale, against
        0.204px for a calibration made from full-resolution frames. The
        geometry was corrected elsewhere; this is about having a model
        worth correcting with.

        Reports whether the board was actually found, which the old flow
        could not do until the whole calibration ran and failed.
        """
        import cv2
        from ..vision.calibration.lens import find_chessboard
        if app.runtime.capture is None:
            return jsonify({"error": "camera is not connected -- "
                           "start tracking first"}), 400
        data = request.json or {}
        cols = int(data.get("pattern_cols", 9))
        rows = int(data.get("pattern_rows", 6))
        ok, raw = app.runtime.capture.read()
        if not ok or raw is None:
            return jsonify({"error": "could not read a frame"}), 400
        gray = raw if raw.ndim == 2 else _bgr_to_gray(raw)
        gray = np.clip(gray, 0, 255).astype(np.uint8)
        found = find_chessboard(gray, (cols, rows)) is not None
        if found:
            app.runtime.lens_frames.append(gray)
        return jsonify({"found": bool(found),
                        "count": len(app.runtime.lens_frames),
                        "size": [int(gray.shape[1]), int(gray.shape[0])]})

    @app.route("/api/calibration/lens/capture", methods=["DELETE"])
    @auth.login_required
    def clear_chessboards():
        app.runtime.lens_frames.clear()
        return jsonify({"ok": True, "count": 0})

    @app.route("/api/calibration/lens", methods=["POST"])
    @auth.login_required
    def calibrate_lens():
        """Body: {"frames": [base64 PNG/JPEG, ...], "pattern_cols": 9,
        "pattern_rows": 6, "square_mm": 25.0}. Frames are the operator's
        own chessboard-at-different-angles captures, taken via the
        dashboard's camera preview."""
        import cv2
        data = request.json or {}
        frames_b64 = data.get("frames", [])
        if frames_b64:
            # Explicit frames still win, so a caller with its own
            # captures (tests, scripts) is unaffected.
            grays = []
            for b64 in frames_b64:
                raw = base64.b64decode(b64.split(",")[-1])
                arr = np.frombuffer(raw, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    grays.append(img)
        else:
            # The normal path: full-resolution frames already captured
            # server-side, never downscaled for a browser.
            grays = list(app.runtime.lens_frames)
        if len(grays) < 4:
            return jsonify({"error": "need at least 4 chessboard captures at "
                           "different angles/positions"}), 400
        try:
            cal, per_frame_err = app.runtime.session.calibrate_lens(
                grays, (int(data.get("pattern_cols", 9)), int(data.get("pattern_rows", 6))),
                float(data.get("square_mm", 25.0)))
        except Exception as e:
            return jsonify({"error": str(e)}), 400
        app.runtime.lens_frames.clear()
        return jsonify({"rms_error": cal.rms_error,
                        "per_frame_errors": per_frame_err,
                        "frames_used": len(per_frame_err),
                        # The resolution the model was FITTED at. An RMS
                        # means nothing without it: 0.44px measured on a
                        # 960-wide preview is 1.7px on the frames this
                        # gets applied to.
                        "calibrated_at": list(cal.image_size)})

    @app.route("/api/calibration/lens", methods=["DELETE"])
    @auth.login_required
    def clear_lens():
        app.runtime.session.clear_lens()
        return jsonify({"ok": True})

    # -----------------------------------------------------------------
    # Calibration: play-area
    # -----------------------------------------------------------------
    @app.route("/api/calibration/playarea", methods=["POST"])
    @auth.login_required
    def calibrate_playarea():
        """Body: {"corners": [[x,y],[x,y],[x,y],[x,y]], "width_mm": 800,
        "height_mm": 600, "px_per_mm": 3.5}. Corners are clicked by the
        operator on the live (raw, lens-corrected-if-available) camera
        preview, in order: top-left, top-right, bottom-right,
        bottom-left."""
        data = request.json or {}
        try:
            corners = data["corners"]
            # Defaults to the mounting this installation actually has
            # (camera facing opposite the projector), so a fresh
            # calibration comes out the right way up without being asked.
            cal = app.runtime.session.calibrate_playarea(
                corners, float(data["width_mm"]), float(data["height_mm"]),
                float(data["px_per_mm"]),
                # The corners arrive in the camera's native pixels (the
                # dashboard scales its clicks up to the size reported in
                # preview_src), so the lens has to be applied at that
                # same size rather than at whatever size it was
                # calibrated from.
                image_size=app.runtime.source_size("raw"),
                flip_180=bool(data.get("flip_180", True)))
        except (KeyError, ValueError) as e:
            return jsonify({"error": f"missing or invalid field: {e}"}), 400
        if app.runtime.pipeline is not None:
            app.runtime.rebuild_pipeline()
        return jsonify({"ok": True, **cal.coverage_summary(app.runtime.geom)})

    @app.route("/api/calibration/playarea/preview", methods=["POST"])
    @auth.login_required
    def preview_playarea():
        """Lets the dashboard show the predicted accuracy for a candidate
        px_per_mm/corners choice BEFORE committing to it, so zoom/coverage
        trade-offs (see docs/VALIDATION.md) are visible while the
        operator is still adjusting, not only after calibrating."""
        from ..vision.calibration.playarea import PlayAreaCalibration
        data = request.json or {}
        try:
            corners = np.asarray(data["corners"], dtype=np.float64)
            width_mm, height_mm = float(data["width_mm"]), float(data["height_mm"])
            px_per_mm = float(data["px_per_mm"])
        except (KeyError, ValueError) as e:
            return jsonify({"error": f"missing or invalid field: {e}"}), 400
        cal = PlayAreaCalibration(corners, width_mm, height_mm, px_per_mm)
        return jsonify(cal.coverage_summary(app.runtime.geom))

    @app.route("/api/calibration/playarea/flip", methods=["POST"])
    @auth.login_required
    def set_playarea_flip():
        """Body: {"flip_180": true|false}.

        Half-turns the metric frame relative to the clicked corners, for
        when the camera faces the opposite way round from the projector --
        which in this installation it permanently does, so this is on by
        default for anything newly calibrated and this endpoint exists to
        correct a calibration saved before the flag did.

        Replaces an earlier rotate-by-180 action: a stated flag can be
        read back and set to a known value, where a toggle action's
        current effect could only be inferred from whether anyone
        remembered how many times they had pressed it.
        """
        data = request.json or {}
        if "flip_180" not in data:
            return jsonify({"error": "missing field: flip_180"}), 400
        try:
            cal = app.runtime.session.set_playarea_flip(bool(data["flip_180"]))
        except RuntimeError as e:
            return jsonify({"error": str(e)}), 400
        if app.runtime.pipeline is not None:
            app.runtime.rebuild_pipeline()
        return jsonify({"ok": True, "flip_180": cal.flip_180,
                        **cal.coverage_summary(app.runtime.geom)})

    @app.route("/api/calibration/playarea", methods=["DELETE"])
    @auth.login_required
    def clear_playarea():
        app.runtime.session.clear_playarea()
        return jsonify({"ok": True})

    # -----------------------------------------------------------------
    # Calibration: detector auto-tune
    # -----------------------------------------------------------------
    @app.route("/api/calibration/detector", methods=["POST"])
    @auth.login_required
    def calibrate_detector():
        """Captures a short burst of LIVE rectified frames (the operator
        has already placed their real markers on the table) and measures
        actual peak/margin statistics from them -- see
        tracker/vision/calibration/detector_tune.py for why this is
        measured from real captures rather than searched blind."""
        data = request.json or {}
        duration_s = float(data.get("duration_s", 3.0))
        expected_ids = set(data.get("expected_ids", [])) or None
        # How many markers the operator has actually put on the table.
        # Without it only the 0.3 fallback separates markers from
        # background, and background wins often enough to set the gate.
        try:
            expected_count = int(data.get("expected_count") or 0) or None
        except (TypeError, ValueError):
            expected_count = None

        if app.runtime.capture is None:
            return jsonify({"error": "camera is not connected -- start tracking first"}), 400

        frames = []
        deadline = time.time() + duration_s
        while time.time() < deadline:
            ok, raw = app.runtime.capture.read()
            if ok and raw is not None:
                gray = raw if raw.ndim == 2 else _bgr_to_gray(raw)
                try:
                    frames.append(app.runtime.session.rectify(gray))
                except Exception:
                    pass
            time.sleep(1.0 / 15.0)

        try:
            cal, report = app.runtime.session.calibrate_detector(
                frames, expected_ids=expected_ids,
                expected_count=expected_count)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        app.runtime.rebuild_pipeline()
        return jsonify(report)

    @app.route("/api/calibration/detector", methods=["DELETE"])
    @auth.login_required
    def reset_detector():
        app.runtime.session.reset_detector()
        app.runtime.rebuild_pipeline()
        return jsonify({"ok": True})

    # -----------------------------------------------------------------
    # Grid measurement (auto-zoom support)
    # -----------------------------------------------------------------
    @app.route("/api/grid/measure", methods=["POST"])
    @auth.login_required
    def measure_grid():
        """Measures the real-world mm/cell of whatever grid is currently
        visible in the camera feed -- the operator turns on Owlbear
        Rodeo's grid overlay first, the ceiling projector displays it on
        the table, and this is what makes "automatic map zooming" actually
        automatic: the extension compares this measurement to the known
        token base size and computes the exact OBR viewport zoom needed,
        no manual trial-and-error required. See tracker/vision/grid.py.
        """
        from ..vision.grid import measure_grid_spacing_mm
        if app.runtime.capture is None:
            return jsonify({"error": "camera is not connected"}), 400
        if app.runtime.session.playarea is None:
            return jsonify({"error": "play-area is not calibrated"}), 400

        ok, raw = app.runtime.capture.read()
        if not ok or raw is None:
            return jsonify({"error": "no frame available from camera"}), 400
        gray = raw if raw.ndim == 2 else _bgr_to_gray(raw)
        try:
            rectified = app.runtime.session.rectify(gray)
        except Exception as e:
            return jsonify({"error": str(e)}), 400

        result = measure_grid_spacing_mm(rectified, app.runtime.session.playarea.px_per_mm)
        if result is None:
            return jsonify({"error": "no grid pattern found -- make sure Owlbear "
                           "Rodeo's grid overlay is turned on and visible on the table"}), 404
        return jsonify(result)

    # -----------------------------------------------------------------
    # Camera lifecycle
    # -----------------------------------------------------------------
    @app.route("/api/tracking", methods=["GET"])
    @auth.login_required
    def get_tracking():
        return jsonify({"motion_track": bool(app.runtime.motion_track)})

    @app.route("/api/tracking", methods=["POST"])
    @auth.login_required
    def set_tracking():
        """Toggles motion tracking -- whether a DETECTED but undecodable
        ring may update a moving token's position, carrying the identity
        it already has.

        On (the default), a drag reports continuously. Off, every reported
        position requires a positive decode of that token's own code,
        which is stricter but reports a drag as a freeze followed by a
        jump when it stops. See Tracker.motion_track.
        """
        data = request.json or {}
        if "motion_track" not in data:
            return jsonify({"error": "missing field: motion_track"}), 400
        app.runtime.motion_track = bool(data["motion_track"])
        app.settings.set("motion_track", app.runtime.motion_track)
        # Rebuild only if there is something to rebuild; the setting is
        # read at build time, so a pipeline that does not exist yet will
        # pick it up when it is created.
        if app.runtime.pipeline is not None:
            app.runtime.rebuild_pipeline()
        return jsonify({"motion_track": app.runtime.motion_track})

    @app.route("/api/camera/start", methods=["POST"])
    @auth.login_required
    def start_camera():
        data = request.json or {}
        url = data.get("url")
        configured, source = camera_url_for(app)
        if not url:
            # Fall back to the configured URL so the dashboard's Start
            # button works without the operator retyping a credentialed
            # RTSP URL that the host already knows.
            url = configured
            if not url:
                return jsonify({"error": "missing camera url"}), 400
        try:
            app.runtime.start(url)
        except RuntimeError as e:
            return jsonify({"error": str(e)}), 400
        # Remembered only when it is not already fixed by the environment,
        # so compose stays the single source of truth where it is used.
        if source != "env" and url != configured:
            app.settings.set("camera_url", url)
        return jsonify({"ok": True, "url": redact(url)})

    @app.route("/api/camera", methods=["GET"])
    @auth.login_required
    def camera_config():
        """Behind auth and REDACTED: an RTSP URL normally embeds the
        camera login, so the full value must never leave the host."""
        url, source = camera_url_for(app)
        return jsonify({
            "configured": url is not None,
            "source": source,
            "url_redacted": redact(url),
            "running": app.runtime.is_running(),
            "editable": source != "env",
        })

    @app.route("/api/camera/stop", methods=["POST"])
    @auth.login_required
    def stop_camera():
        """Stop is deliberately temporary -- it does not forget the
        remembered URL, so a stop/start cycle (or a restart) does not cost
        the operator the credential again. DELETE /api/camera forgets it."""
        app.runtime.stop()
        return jsonify({"ok": True})

    @app.route("/api/camera", methods=["DELETE"])
    @auth.login_required
    def forget_camera():
        app.runtime.stop()
        app.settings.set("camera_url", None)
        return jsonify({"ok": True})


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=5000, threaded=True)
