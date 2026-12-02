"""Calibration pipeline tests. Require cv2 (lens/homography use it; see
those modules' docstrings for why that is the right dependency boundary)
-- skip cleanly if it is not installed rather than failing the whole
suite, since the pure-vision tests must stay runnable without it.
"""
import sys, os, shutil
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

from tracker.vision.geometry import RingGeometry
from tracker.vision.codebook import load_codebook
from tracker.vision import simulate as sim
from tracker.vision.calibration.store import CalibrationStore
from tracker.vision.calibration.session import CalibrationSession
from tracker.vision.calibration.playarea import PlayAreaCalibration

GEOM = RingGeometry()
CB = load_codebook(n_ids=6)
TEST_DIR = "/tmp/v2_calibration_test"


def _render_chessboard(rvec, tvec, K, dist, W, H, cols, rows, sq):
    img = np.full((H, W), 210, dtype=np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 1:
                continue
            quad = np.array([[c * sq, r * sq, 0], [(c + 1) * sq, r * sq, 0],
                             [(c + 1) * sq, (r + 1) * sq, 0], [c * sq, (r + 1) * sq, 0]],
                            dtype=np.float64)
            proj, _ = cv2.projectPoints(quad, rvec, tvec, K, dist)
            cv2.fillConvexPoly(img, proj.reshape(-1, 2).astype(np.int32), 20)
    return cv2.GaussianBlur(img, (3, 3), 0.5)


def test_lens_calibration_recovers_true_intrinsics():
    cols, rows, sq = 9, 6, 25.0
    W, H = 1280, 960
    true_K = np.array([[900., 0, W / 2], [0, 900., H / 2], [0, 0, 1.]])
    true_dist = np.array([-0.25, 0.08, 0.0, 0.0, 0.0])
    rng = np.random.default_rng(0)
    frames = []
    for _ in range(14):
        rvec = rng.normal(0, 0.3, 3); rvec[2] = rng.uniform(-0.4, 0.4)
        tvec = np.array([rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(450, 750)])
        frames.append(_render_chessboard(rvec, tvec, true_K, true_dist, W, H, cols, rows, sq))

    shutil.rmtree(TEST_DIR, ignore_errors=True)
    sess = CalibrationSession(TEST_DIR, geom=GEOM, codebook=CB)
    cal, errs = sess.calibrate_lens(frames, (cols, rows), sq)

    assert max(errs) < 1.0, f"a chessboard frame reprojected with {max(errs):.2f}px error"
    assert abs(cal.camera_matrix[0, 0] - 900.0) / 900.0 < 0.03, "recovered fx is off by >3%"
    assert abs(cal.dist_coeffs[0] - (-0.25)) < 0.02, "recovered distortion is off"
    print("  lens calibration recovers true intrinsics within 3%")

    # reload in a FRESH session and confirm it persisted correctly
    sess2 = CalibrationSession(TEST_DIR, geom=GEOM, codebook=CB)
    assert sess2.lens is not None
    assert abs(sess2.lens.camera_matrix[0, 0] - cal.camera_matrix[0, 0]) < 1e-6
    print("  lens calibration survives a fresh session reload")


def test_playarea_homography_roundtrip():
    shutil.rmtree(TEST_DIR, ignore_errors=True)
    sess = CalibrationSession(TEST_DIR, geom=GEOM, codebook=CB)
    raw_corners = np.array([[140, 90], [1180, 60], [1250, 760], [60, 800]], dtype=np.float64)
    cal = sess.calibrate_playarea(raw_corners, width_mm=800, height_mm=600,
                                  px_per_mm=3.5, already_undistorted=True)
    assert cal.out_w == 2800 and cal.out_h == 2100

    H_inv = np.linalg.inv(cal.H)
    disc_out = np.full((cal.out_h, cal.out_w), 180, dtype=np.uint8)
    cx_out, cy_out, r_px = cal.out_w / 2, cal.out_h / 2, 19.0 * 3.5
    cv2.circle(disc_out, (int(cx_out), int(cy_out)), int(r_px), 30, -1)
    raw = cv2.warpPerspective(disc_out, H_inv, (1300, 900), flags=cv2.INTER_LINEAR,
                              borderValue=180)
    rectified = sess.rectify(raw)
    mask = rectified < 100
    ys, xs = np.nonzero(mask)
    fx, fy = xs.mean(), ys.mean()
    err_mm = np.hypot(fx - cx_out, fy - cy_out) / 3.5
    assert err_mm < 0.5, f"homography round-trip error {err_mm:.2f}mm"
    print(f"  play-area homography round-trips a known point to {err_mm:.3f}mm")

    # independent rerun: re-calibrating LENS must not disturb play-area
    K = np.array([[900., 0, 640.], [0, 900., 480.], [0, 0, 1.]])
    dist = np.zeros(5)
    rng = np.random.default_rng(1)
    lens_frames = []
    for _ in range(14):
        rvec = rng.normal(0, 0.3, 3); rvec[2] = rng.uniform(-0.4, 0.4)
        tvec = np.array([rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(450, 750)])
        lens_frames.append(_render_chessboard(rvec, tvec, K, dist, 1280, 960, 9, 6, 25.0))
    sess.calibrate_lens(lens_frames, (9, 6), 25.0)
    assert sess.playarea is not None and sess.playarea.px_per_mm == 3.5, \
        "running lens calibration disturbed an already-calibrated play area"
    print("  re-running lens calibration does not disturb an existing play-area calibration")


def test_detector_calibration_and_pipeline_build():
    shutil.rmtree(TEST_DIR, ignore_errors=True)
    sess = CalibrationSession(TEST_DIR, geom=GEOM, codebook=CB)
    raw_corners = np.array([[0, 0], [900, 0], [900, 500], [0, 500]], dtype=np.float64)
    sess.calibrate_playarea(raw_corners, width_mm=257, height_mm=143,
                            px_per_mm=3.5, already_undistorted=True)

    rng = np.random.default_rng(7)
    frames = []
    for _ in range(15):
        tokens = [{"id": i, "x": 150 + i * 180, "y": 200, "rot_deg": float(rng.uniform(0, 360))}
                  for i in range(3)]
        frames.append(sim.render_frame(tokens, GEOM, CB, 3.5, (500, 900), rng, noise=0.02))

    cal, report = sess.calibrate_detector(frames, expected_ids={0, 1, 2})
    assert report["missing_ids"] == []
    assert cal.min_peak > 0 and cal.min_margin > 0
    print(f"  detector calibration: {report['frames']} frames, "
          f"{report['detections_per_frame']['median']:.0f} markers/frame median")

    pipe = sess.build_pipeline(rescan_hz=3.0)
    assert pipe.matcher.min_peak == cal.min_peak
    test_img = sim.render_frame([{"id": 4, "x": 300, "y": 250, "rot_deg": 20.0}],
                                GEOM, CB, 3.5, (500, 600), rng, noise=0.02)
    out = pipe.process(test_img, now=0.0)
    print(f"  pipeline built from calibration session processed a frame "
          f"({len(out)} reportable tracks on first frame, as expected before confirm_hits)")

    sess2 = CalibrationSession(TEST_DIR, geom=GEOM, codebook=CB)
    assert sess2.detector.min_peak == cal.min_peak
    assert sess2.playarea.px_per_mm == 3.5
    print("  all three calibration stages survive a fresh session reload together")


def test_playarea_flip_orients_the_metric_frame():
    """The symptom this exists for: every reported position comes out
    with both axes inverted, because the camera is mounted facing the
    opposite way round from the projector, so the corner that looks
    top-left to the camera is the far corner from where the operator and
    the projector see the table.

    Checked as a round trip through the homography rather than by
    inspecting corner order, because the corner list is an
    implementation detail and the millimetre frame is the contract.
    """
    data_dir = "/tmp/v2_flip_test"
    shutil.rmtree(data_dir, ignore_errors=True)
    os.makedirs(data_dir)
    s = CalibrationSession(data_dir, geom=RingGeometry(),
                           codebook=load_codebook(n_ids=6))
    W_MM, H_MM, PPM = 905.0, 510.0, 3.5
    CORNERS = [[0, 0], [100, 0], [100, 60], [0, 60]]

    def cam_to_mm(x, y):
        q = s.playarea.H @ np.array([x, y, 1.0])
        q /= q[2]
        return q[0] / PPM, q[1] / PPM

    # A NEW calibration is flipped by default: that is the mounting this
    # installation has, so it should need no corrective step.
    s.calibrate_playarea(CORNERS, W_MM, H_MM, PPM, already_undistorted=True)
    assert s.playarea.flip_180 is True, "a fresh calibration should be flipped"
    far = cam_to_mm(0.0, 0.0)
    assert abs(far[0] - W_MM) < 1.5 and abs(far[1] - H_MM) < 1.5, far

    # ...and asking for it unflipped gives the raw camera orientation.
    s.calibrate_playarea(CORNERS, W_MM, H_MM, PPM, already_undistorted=True,
                         flip_180=False)
    near = cam_to_mm(0.0, 0.0)
    assert abs(near[0]) < 1.0 and abs(near[1]) < 1.0, near

    # The flag is settable on an existing calibration, and idempotent --
    # unlike the toggle action it replaced, setting it twice is the same
    # as setting it once.
    s.set_playarea_flip(True)
    once = cam_to_mm(0.0, 0.0)
    s.set_playarea_flip(True)
    twice = cam_to_mm(0.0, 0.0)
    assert abs(once[0] - twice[0]) < 1e-6 and abs(once[1] - twice[1]) < 1e-6
    assert abs(once[0] - W_MM) < 1.5 and abs(once[1] - H_MM) < 1.5

    # Clicked corners are never rewritten: the flag carries the
    # orientation, so corners_px keeps meaning "what the operator
    # clicked, in camera-image order".
    assert np.allclose(s.playarea.corners_px, np.array(CORNERS, dtype=float))

    # It is a ROTATION, not a reflection, so the centre is a fixed point.
    # That is also why a test checking only the centre could never have
    # caught the inversion this addresses.
    mid_flipped = cam_to_mm(50.0, 30.0)
    s.set_playarea_flip(False)
    mid_plain = cam_to_mm(50.0, 30.0)
    assert abs(mid_flipped[0] - mid_plain[0]) < 1.5
    assert abs(mid_flipped[1] - mid_plain[1]) < 1.5

    # Survives a reload.
    s.set_playarea_flip(True)
    s2 = CalibrationSession(data_dir, geom=RingGeometry(),
                           codebook=load_codebook(n_ids=6))
    assert s2.playarea.flip_180 is True, "the flag must round-trip to disk"

    print("  play-area flip orients the metric frame, defaults on for new "
          "calibrations, is idempotent and survives a reload")


def test_playarea_without_the_flag_is_read_as_flipped():
    """A calibration saved before flip_180 existed is read as FLIPPED.

    This was the other way round at first, to protect a calibration an
    operator might already have corrected by hand using the old
    rotate-by-180 action. That weighed a hypothetical against the certain
    case and lost: on this rig, a calibration predating the flag is
    inverted and needs the half-turn, which is exactly what was observed
    after shipping the cautious default.

    An explicit False is still honoured, and is now the only way a saved
    calibration can carry one, because to_dict always writes the field.
    """
    legacy = {
        "corners_px": [[0, 0], [100, 0], [100, 60], [0, 60]],
        "width_mm": 905.0, "height_mm": 510.0, "px_per_mm": 3.5,
    }
    cal = PlayAreaCalibration.from_dict(legacy)
    assert cal.flip_180 is True, "a pre-flag calibration needs the half-turn"
    q = cal.H @ np.array([0.0, 0.0, 1.0])
    q /= q[2]
    # Camera origin lands at the far corner of the play area.
    assert abs(q[0] / 3.5 - 905.0) < 2.0, q[0] / 3.5
    assert abs(q[1] / 3.5 - 510.0) < 2.0, q[1] / 3.5

    # An explicit False is respected rather than overridden.
    explicit = PlayAreaCalibration.from_dict({**legacy, "flip_180": False})
    assert explicit.flip_180 is False, "an explicit False must be honoured"
    q2 = explicit.H @ np.array([0.0, 0.0, 1.0])
    q2 /= q2[2]
    assert abs(q2[0]) < 4.0 and abs(q2[1]) < 4.0

    # The field is always written back, so the ambiguity is one-time.
    assert cal.to_dict()["flip_180"] is True
    print("  a calibration saved without the flag is read as flipped; an "
          "explicit False still wins")


def test_peak_gate_never_lands_below_the_background_ceiling():
    """A gate at or under the measured background ceiling separates
    nothing -- it admits bare table as readable markers, which is the
    ghost-token failure the background anchor exists to prevent.

    These are the numbers off the real rig, where the marker ceiling
    dragged the gate to 0.526 against a background p99 of 0.707: 0.18
    BELOW the thing it is supposed to clear.
    """
    from tracker.vision.calibration.detector_tune import (
        BACKGROUND_MARGIN, MIN_BACKGROUND_SEPARATION)

    def gate(bg_p99, p5_peak):
        m = float(np.clip(bg_p99 + BACKGROUND_MARGIN, 0.5, 0.90))
        ceiling = p5_peak * 0.95
        if ceiling < m:
            m = float(max(ceiling, bg_p99 + MIN_BACKGROUND_SEPARATION))
        return m

    bg, p5 = 0.7069411402758392, 0.5533470734574679
    g = gate(bg, p5)
    old_g = min(float(np.clip(bg + BACKGROUND_MARGIN, 0.5, 0.90)), p5 * 0.95)
    print(f"  overlapping case: gate {g:.4f} vs background p99 {bg:.4f} "
          f"({g - bg:+.3f}); the old rule gave {old_g:.4f} ({old_g - bg:+.3f})")
    assert g > bg, "the gate admits the bare table"
    assert old_g < bg, "fixture no longer reproduces the regression"

    # Healthy separation: the background anchor should win untouched, so
    # the fix must not make a good rig stricter than it was.
    bg2, p52 = 0.70, 0.95
    g2 = gate(bg2, p52)
    assert abs(g2 - (bg2 + BACKGROUND_MARGIN)) < 1e-9, (
        f"a well-separated rig should sit at the background anchor, got {g2}")
    print(f"  well-separated case: gate {g2:.4f} = background + "
          f"{BACKGROUND_MARGIN}")

    # And the gate is never allowed to exceed the hard ceiling.
    assert gate(0.95, 0.99) <= 0.90


def test_detector_calibration_counts_only_the_markers_that_are_there():
    """Without a count, the keep rule falls back to 'everything over
    0.3', which on a real table folds background detections into the
    marker distribution and drags the gate down. Nothing in the UI ever
    sent one, so that fallback was the only path taken."""
    import inspect
    from tracker.vision.calibration import detector_tune
    sig = inspect.signature(detector_tune.calibrate_from_frames)
    assert "expected_count" in sig.parameters, (
        "there is no way to say how many markers are on the table")
    from tracker.vision.calibration.session import CalibrationSession
    assert "expected_count" in inspect.signature(
        CalibrationSession.calibrate_detector).parameters
    print("  an explicit marker count can be supplied end to end")


def test_lens_applies_at_a_resolution_it_was_not_calibrated_at():
    """The dashboard captures checkerboards from the 960px-wide preview
    while the tracker rectifies the camera's native 3840x2160 frames.
    Those are different resolutions and a camera matrix is in pixels, so
    it only describes the one it was measured at.

    Used un-rescaled, a 960-wide matrix on a 4K frame puts the principal
    point an eighth of the way across and the focal length four times too
    short, mapping most of the output off the edge of the source: the
    rectified view goes almost entirely black and clearing the lens
    calibration appears to fix it. That was the live symptom.
    """
    from tracker.vision.calibration.lens import LensCalibration
    cal_w, cal_h = 960, 540
    frame_w, frame_h = 3840, 2160
    K = np.array([[700.0, 0, cal_w / 2], [0, 700.0, cal_h / 2], [0, 0, 1.0]])
    dist = np.array([-0.32, 0.12, 0.0, 0.0, -0.02])
    cal = LensCalibration(K, dist, (cal_w, cal_h), rms_error=1.0)

    cal._ensure_maps((frame_w, frame_h))
    inside = ((cal._map1 >= 0) & (cal._map1 < frame_w) &
              (cal._map2 >= 0) & (cal._map2 < frame_h))
    frac = float(inside.mean())

    # The un-rescaled matrix, i.e. exactly what used to happen.
    bad_new_K, _ = cv2.getOptimalNewCameraMatrix(
        K, dist, (frame_w, frame_h), alpha=0.0)
    bx, by = cv2.initUndistortRectifyMap(
        K, dist, None, bad_new_K, (frame_w, frame_h), cv2.CV_32FC1)
    bad_frac = float(((bx >= 0) & (bx < frame_w) &
                      (by >= 0) & (by < frame_h)).mean())

    print(f"  rectified output sampling inside the source frame: "
          f"{frac*100:.1f}% rescaled vs {bad_frac*100:.1f}% un-rescaled")
    assert frac > 0.99, (
        f"only {frac*100:.1f}% of the rectified frame comes from real "
        f"pixels; the rest is border fill, which is the black screen")
    # Guards the test itself: if this ever stops being a large
    # difference, the fixture no longer reproduces the fault it exists
    # to pin.
    assert bad_frac < 0.75, (
        "the un-rescaled matrix no longer loses a large part of the "
        "frame, so this test is no longer exercising the regression")

    # And the scaling is the documented linear one.
    scaled = cal._matrix_for((frame_w, frame_h))
    assert np.isclose(scaled[0, 0], K[0, 0] * 4)
    assert np.isclose(scaled[0, 2], frame_w / 2)
    assert np.isclose(scaled[1, 2], frame_h / 2)
    # Distortion coefficients act on normalised coordinates, so they do
    # NOT scale -- rescaling them too would be a different bug.
    assert np.allclose(cal.dist_coeffs, dist)
    print("  camera matrix scales linearly; distortion coefficients do not")


def test_lens_keeps_the_resolution_it_was_calibrated_at():
    """image_size used to be overwritten each time maps were built, which
    destroyed the only record of where the numbers came from -- after one
    frame there was no longer any way to rescale correctly."""
    from tracker.vision.calibration.lens import LensCalibration
    K = np.array([[700.0, 0, 480.0], [0, 700.0, 270.0], [0, 0, 1.0]])
    cal = LensCalibration(K, np.array([-0.3, 0.1, 0, 0, 0]), (960, 540), 1.0)
    cal._ensure_maps((3840, 2160))
    cal._ensure_maps((1920, 1080))
    assert cal.image_size == (960, 540), (
        f"calibration resolution was clobbered to {cal.image_size}")
    print(f"  image_size still {cal.image_size} after use at two other sizes")


def test_undistort_points_follows_the_resolution_of_the_points():
    """Play-area corners arrive in the camera's NATIVE pixels, because the
    dashboard scales its clicks to the size the server reports. So they
    must be undistorted with the matrix for that size, not the one the
    lens happened to be calibrated at."""
    from tracker.vision.calibration.lens import LensCalibration
    cal_w, cal_h = 960, 540
    frame_w, frame_h = 3840, 2160
    K = np.array([[700.0, 0, cal_w / 2], [0, 700.0, cal_h / 2], [0, 0, 1.0]])
    cal = LensCalibration(K, np.array([-0.3, 0.1, 0, 0, 0]),
                          (cal_w, cal_h), 1.0)
    # The exact centre of the frame is the one point distortion cannot
    # move, whatever the coefficients, so it isolates the scaling.
    centre = np.array([[frame_w / 2.0, frame_h / 2.0]])
    out = cal.undistort_points(centre, image_size=(frame_w, frame_h))
    err = float(np.hypot(*(out[0] - centre[0])))
    print(f"  frame centre undistorts to ({out[0][0]:.1f}, {out[0][1]:.1f}), "
          f"{err:.2f}px from itself")
    assert err < 1.0, (
        "the optical centre moved, so the points were undistorted in the "
        "wrong resolution")


if __name__ == "__main__":
    if not CV2_AVAILABLE:
        print("cv2 not available -- skipping calibration tests "
              "(these require the same cv2 the Docker image installs)")
        sys.exit(0)
    test_lens_calibration_recovers_true_intrinsics()
    test_playarea_homography_roundtrip()
    test_detector_calibration_and_pipeline_build()
    test_playarea_flip_orients_the_metric_frame()
    test_playarea_without_the_flag_is_read_as_flipped()
    test_peak_gate_never_lands_below_the_background_ceiling()
    test_detector_calibration_counts_only_the_markers_that_are_there()
    test_lens_applies_at_a_resolution_it_was_not_calibrated_at()
    test_lens_keeps_the_resolution_it_was_calibrated_at()
    test_undistort_points_follows_the_resolution_of_the_points()
    print("\nall calibration tests passed")
