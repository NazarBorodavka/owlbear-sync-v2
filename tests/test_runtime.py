"""TrackerRuntime integration test: exercises the real rectify -> pipeline
-> publish path by injecting synthetic frames directly via
process_frame(), with no RTSP capture or background thread involved.
Requires cv2 (play-area calibration does) -- skips cleanly if absent.
"""
import sys, os, shutil, time, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

from tracker.runtime import TrackerRuntime
from tracker.vision import simulate as sim

TEST_DIR = "/tmp/v2_runtime_test"


def test_process_frame_reports_tokens_with_correct_mm_positions():
    shutil.rmtree(TEST_DIR, ignore_errors=True)
    rt = TrackerRuntime(TEST_DIR, n_ids=6)
    px_mm = 3.5
    width_mm, height_mm = 257.0, 143.0   # matches a 900x500px raw frame at this scale
    corners = np.array([[0, 0], [900, 0], [900, 500], [0, 500]], dtype=np.float64)
    # flip_180=False explicitly: in this synthetic setup the raw frame IS
    # the play area, 1:1 and the same way up, so there is no half-turn
    # between camera and projector to correct. The real installation has
    # one, which is why calibrate_playarea defaults it to True -- see
    # test_flip_180_inverts_reported_positions_end_to_end for that path.
    rt.session.calibrate_playarea(corners, width_mm, height_mm, px_mm,
                                  already_undistorted=True, flip_180=False)
    rt.prepare_pipeline()

    rng = np.random.default_rng(3)
    true_x_mm, true_y_mm = 120.0, 80.0
    for _ in range(4):   # a couple of frames so the track confirms (confirm_hits)
        tokens = [{"id": 2, "x": true_x_mm * px_mm, "y": true_y_mm * px_mm,
                  "rot_deg": 30.0}]
        raw = sim.render_frame(tokens, rt.geom, rt.codebook, px_mm, (500, 900), rng,
                               noise=0.02)
        ok = rt.process_frame(raw)
        assert ok, rt.latest()["error"]

    out = rt.latest()
    assert out["play_area_mm"] == (width_mm, height_mm)
    assert len(out["tokens"]) == 1, f"expected 1 reported token, got {out['tokens']}"
    t = out["tokens"][0]
    assert t["marker_id"] == 2
    err_mm = np.hypot(t["x_mm"] - true_x_mm, t["y_mm"] - true_y_mm)
    assert err_mm < 1.0, f"position error {err_mm:.2f}mm"
    print(f"  TrackerRuntime.process_frame reports id={t['marker_id']} at "
          f"({t['x_mm']:.1f},{t['y_mm']:.1f})mm, true ({true_x_mm},{true_y_mm})mm "
          f"-- {err_mm:.2f}mm error")


def test_process_frame_handles_bgr_input_like_a_real_camera():
    """cv2.VideoCapture hands back BGR frames, not the grayscale this
    module tests with elsewhere -- verifies the 3-channel path actually
    works, not just that it does not crash."""
    shutil.rmtree(TEST_DIR, ignore_errors=True)
    rt = TrackerRuntime(TEST_DIR, n_ids=6)
    px_mm = 3.5
    corners = np.array([[0, 0], [900, 0], [900, 500], [0, 500]], dtype=np.float64)
    rt.session.calibrate_playarea(corners, 257.0, 143.0, px_mm, already_undistorted=True)
    rt.prepare_pipeline()

    rng = np.random.default_rng(9)
    tokens = [{"id": 5, "x": 100 * px_mm, "y": 70 * px_mm, "rot_deg": 10.0}]
    gray = sim.render_frame(tokens, rt.geom, rt.codebook, px_mm, (500, 900), rng, noise=0.02)
    bgr = np.stack([gray * 255, gray * 255, gray * 255], axis=-1).astype(np.uint8)
    for _ in range(4):
        assert rt.process_frame(bgr), rt.latest()["error"]
    out = rt.latest()
    assert len(out["tokens"]) == 1 and out["tokens"][0]["marker_id"] == 5
    print("  process_frame correctly handles 3-channel BGR input (as cv2.VideoCapture yields)")


def test_process_frame_before_calibration_fails_clearly():
    shutil.rmtree(TEST_DIR, ignore_errors=True)
    rt = TrackerRuntime(TEST_DIR, n_ids=6)
    try:
        rt.prepare_pipeline()
        assert False, "should have raised -- no play-area calibration exists"
    except RuntimeError as e:
        assert "play-area" in str(e)
        print(f"  prepare_pipeline() fails with a clear message before calibration: {e}")




def test_start_is_idempotent():
    """Calling start() again must not leave the previous capture and loop
    thread alive.

    Reachable in normal use from two directions: boot auto-start runs on
    a background thread while the dashboard's Start button is already
    clickable, and the button itself can be clicked twice. The failure it
    caused was not subtle -- each extra start() left another live RTSP
    session against a camera that serves exactly one, so every session
    stalled. Observed on a deployed server as a 30s ffmpeg stream
    timeout, frames frozen, and reconnects stuck at 0 (the counter being
    read belonged to the newest object while an abandoned one held the
    camera).
    """
    import threading
    import tracker.capture as capture_mod

    created = []

    class FakeCapture:
        reconnects = 0

        def __init__(self, url):
            self.url = url
            self.released = False
            created.append(self)

        def read(self):
            return False, None

        def wait_for_frame(self, timeout=1.0):
            time.sleep(0.02)
            return False

        def release(self):
            self.released = True

    real = capture_mod.RtspCapture
    capture_mod.RtspCapture = FakeCapture
    d = tempfile.mkdtemp()
    try:
        rt = TrackerRuntime(d)
        for _ in range(3):
            rt.start("rtsp://example/stream")
        time.sleep(0.3)

        loops = [t for t in threading.enumerate() if t.name == "tracker-loop"]
        assert len(loops) == 1, f"{len(loops)} loop threads survived start() x3"
        orphaned = [c for c in created if not c.released]
        assert len(orphaned) == 1, (
            f"{len(orphaned)} captures left holding the camera; only the "
            f"current one should be unreleased")
        assert orphaned[0] is rt.capture

        rt.stop()
        time.sleep(0.2)
        assert all(c.released for c in created), "stop() left a capture open"
        assert not [t for t in threading.enumerate() if t.name == "tracker-loop"]
        print("  start() is idempotent: 3 starts leave 1 capture, 1 loop thread")
    finally:
        capture_mod.RtspCapture = real
        shutil.rmtree(d, ignore_errors=True)


def test_flip_180_inverts_reported_positions_end_to_end():
    """The default orientation, checked through the whole runtime rather
    than only at the calibration layer.

    The camera in this installation is mounted facing the opposite way
    round from the projector, so calibrate_playarea defaults flip_180
    True and a marker the camera sees near one corner must be reported
    from the diagonally opposite one. Asserted end to end because the
    flag has to survive the pipeline rebuild and the fused remap, not
    just produce the right homography in isolation.
    """
    shutil.rmtree(TEST_DIR, ignore_errors=True)
    rt = TrackerRuntime(TEST_DIR, n_ids=6)
    px_mm = 3.5
    width_mm, height_mm = 257.0, 143.0
    corners = np.array([[0, 0], [900, 0], [900, 500], [0, 500]], dtype=np.float64)
    # No flip_180 argument: take the shipped default.
    rt.session.calibrate_playarea(corners, width_mm, height_mm, px_mm,
                                  already_undistorted=True)
    assert rt.session.playarea.flip_180 is True, \
        "calibrate_playarea should default to the mounting this rig has"
    rt.prepare_pipeline()

    rng = np.random.default_rng(3)
    cam_x_mm, cam_y_mm = 120.0, 80.0
    for _ in range(4):
        tokens = [{"id": 2, "x": cam_x_mm * px_mm, "y": cam_y_mm * px_mm,
                  "rot_deg": 30.0}]
        raw = sim.render_frame(tokens, rt.geom, rt.codebook, px_mm, (500, 900),
                               rng, noise=0.02)
        assert rt.process_frame(raw), rt.latest()["error"]

    out = rt.latest()
    assert len(out["tokens"]) == 1, out["tokens"]
    t = out["tokens"][0]
    # Half a turn about the centre of the play area.
    want_x, want_y = width_mm - cam_x_mm, height_mm - cam_y_mm
    err = np.hypot(t["x_mm"] - want_x, t["y_mm"] - want_y)
    assert err < 1.5, (f"expected ({want_x:.1f},{want_y:.1f})mm, got "
                       f"({t['x_mm']:.1f},{t['y_mm']:.1f})mm -- {err:.2f}mm off")
    print(f"  flip_180 default puts a marker seen at ({cam_x_mm},{cam_y_mm})mm "
          f"by the camera at ({t['x_mm']:.1f},{t['y_mm']:.1f})mm in the play "
          f"area -- half a turn, {err:.2f}mm error")


if __name__ == "__main__":
    if not CV2_AVAILABLE:
        print("cv2 not available -- skipping runtime tests")
        sys.exit(0)
    test_process_frame_before_calibration_fails_clearly()
    test_process_frame_reports_tokens_with_correct_mm_positions()
    test_flip_180_inverts_reported_positions_end_to_end()
    test_process_frame_handles_bgr_input_like_a_real_camera()
    test_start_is_idempotent()
    print("\nall runtime tests passed")
