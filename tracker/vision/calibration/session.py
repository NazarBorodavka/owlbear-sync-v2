"""Orchestrates the three independent calibration stages (lens, play-area,
detector) behind one object: loads whatever is already persisted at
startup, lets any ONE stage be re-run and re-saved without touching the
others, and builds the rectification + detection pipeline the running
system actually uses from whatever is currently calibrated.

This is the concrete shape of "each part able to be rerun separately and
with persistent storage": each stage genuinely has its own file (see
store.py) and its own calibrate_* function, and this class only ever
reads/writes the ONE stage it was asked to touch.
"""
import numpy as np

try:
    import cv2
except ImportError:   # pragma: no cover
    cv2 = None

from .store import CalibrationStore
from .lens import LensCalibration, calibrate_from_frames as calibrate_lens
from .playarea import PlayAreaCalibration
from .detector_tune import DetectorCalibration, calibrate_from_frames as calibrate_detector
from ..geometry import RingGeometry
from ..pipeline import Pipeline


class CalibrationSession:
    def __init__(self, store_dir, geom=None, codebook=None):
        self.store = CalibrationStore(store_dir)
        self.geom = geom or RingGeometry()
        self.codebook = codebook
        self.lens = None
        self.playarea = None
        self.detector = DetectorCalibration.defaults()
        # Cached fused lens+homography remap (see rectify). Invalidated
        # whenever EITHER calibration changes -- a stale map would keep
        # silently rectifying against the old geometry, which is exactly
        # the kind of fault that looks like a tracking regression.
        self._fused_x = self._fused_y = None
        self._fused_key = None
        self._load_all()

    # ---- loading -------------------------------------------------------
    def _load_all(self):
        lens_payload = self.store.load("lens")
        if lens_payload:
            self.lens = LensCalibration.from_dict(lens_payload["data"])
            self._fused_key = None
        area_payload = self.store.load("playarea")
        if area_payload:
            self.playarea = PlayAreaCalibration.from_dict(area_payload["data"])
            self._fused_key = None
        det_payload = self.store.load("detector")
        if det_payload:
            self.detector = DetectorCalibration.from_dict(det_payload["data"])

    # ---- stage 1: lens ---------------------------------------------------
    def calibrate_lens(self, gray_frames, pattern_size=(9, 6), square_mm=25.0):
        cal, per_frame_err = calibrate_lens(gray_frames, pattern_size, square_mm)
        self.lens = cal
        self._fused_key = None
        self.store.save("lens", cal.to_dict())
        return cal, per_frame_err

    def clear_lens(self):
        """Lens calibration is the one stage genuinely optional at
        startup (see lens.py) -- clearing it falls back to an identity
        transform rather than leaving the rest of the pipeline unable to
        run."""
        self.lens = None
        self._fused_key = None
        self.store.clear("lens")

    # ---- stage 2: play-area ----------------------------------------------
    def calibrate_playarea(self, corners_px, width_mm, height_mm, px_per_mm,
                           already_undistorted=False, image_size=None,
                           flip_180=True):
        """corners_px are in RAW camera pixel coordinates by default (what
        an operator clicks on the live, un-rectified feed) and are run
        through the current lens calibration first, so play-area
        calibration always operates in undistorted space regardless of
        whether the operator clicked before or after lens calibration was
        run. Pass already_undistorted=True to skip that if the caller has
        already done it.

        flip_180 defaults TRUE because in this installation the camera is
        permanently mounted facing the opposite way round from the
        projector, so the metric frame has to be half-turned relative to
        the corners as the camera sees them or every position comes out
        inverted on both axes. It is a property of the mounting, so it is
        the default rather than a correction to remember. See
        PlayAreaCalibration for why it is a flag and not a reordering of
        the corners.
        """
        pts = np.asarray(corners_px, dtype=np.float64)
        if not already_undistorted and self.lens is not None:
            # image_size is the resolution corners_px is expressed in --
            # the camera's native frame size, since that is what the
            # dashboard scales clicks to. It was previously accepted and
            # then ignored, so these points were undistorted with a
            # matrix belonging to whatever resolution the lens happened
            # to be calibrated at: correct only by coincidence.
            pts = self.lens.undistort_points(pts, image_size=image_size)
        cal = PlayAreaCalibration(pts, width_mm, height_mm, px_per_mm,
                                  flip_180=flip_180)
        self.playarea = cal
        self._fused_key = None
        self.store.save("playarea", cal.to_dict())
        return cal

    def set_playarea_flip(self, flip_180):
        """Sets the half-turn on the existing play area and re-derives.

        Supersedes an earlier rotate-by-180 action that reordered the
        stored corners. A flag is better than an action for the same
        reason the default is True: the orientation is a fixed property
        of how the camera is mounted, so it wants to be a stated,
        inspectable, idempotent setting rather than something whose
        current state can only be inferred from whether somebody
        remembered to press a button an odd or even number of times.

        corners_px is left exactly as the operator clicked it.
        """
        if self.playarea is None:
            raise RuntimeError("play-area is not calibrated -- nothing to flip")
        pa = self.playarea
        cal = PlayAreaCalibration(pa.corners_px, pa.width_mm, pa.height_mm,
                                  pa.px_per_mm, flip_180=bool(flip_180))
        self.playarea = cal
        self._fused_key = None
        self.store.save("playarea", cal.to_dict())
        return cal

    def clear_playarea(self):
        self.playarea = None
        self._fused_key = None
        self.store.clear("playarea")

    # ---- stage 3: detector thresholds -------------------------------------
    def calibrate_detector(self, rectified_frames, expected_ids=None,
                           expected_count=None):
        if self.codebook is None:
            raise RuntimeError("CalibrationSession needs a codebook to calibrate "
                              "detector thresholds -- pass one at construction")
        cal, report = calibrate_detector(rectified_frames, self.geom,
                                         self.playarea.px_per_mm, self.codebook,
                                         expected_ids=expected_ids,
                                         expected_count=expected_count)
        self.detector = cal
        self.store.save("detector", cal.to_dict())
        return cal, report

    def reset_detector(self):
        self.detector = DetectorCalibration.defaults()
        self.store.clear("detector")

    # ---- runtime use -------------------------------------------------------
    def rectify(self, raw_frame):
        """Raw camera frame -> metric top-down frame at the calibrated
        px_per_mm. Requires play-area calibration (there is no meaningful
        fallback for "what scale is this"); lens undistortion is applied
        first if available, skipped otherwise."""
        if self.playarea is None:
            raise RuntimeError("play-area is not calibrated yet -- run "
                              "calibrate_playarea() before rectify()")
        if self.lens is None:
            return self.playarea.warp(raw_frame)

        # Lens undistortion and the play-area warp are FUSED into a
        # single remap, built once and cached.
        #
        # Done separately they are two full-image interpolation passes --
        # a 4K->4K remap, then a 4K->output warpPerspective, with an
        # 8.3M-pixel intermediate in between. Fused, every frame is one
        # remap straight from the raw frame to the rectified output.
        # Measured: 9.6ms -> 2.7ms here, and rectify was 113.9ms on the
        # deployed server, over half of its entire 225ms frame budget.
        #
        # The composition works because initUndistortRectifyMap's maps
        # already answer "for this undistorted pixel, where is the source
        # in the distorted frame"; warping those two map ARRAYS by H
        # resamples that answer into rectified space.
        #
        # Checked rather than assumed, since this changes the resampling:
        # across 1420 decodes on still/occluded footage the decoded-id
        # counts are the same (900 vs 900, 522 vs 521) and the mean
        # decode peak is marginally HIGHER fused (0.9511 vs 0.9473) --
        # expected, since one interpolation pass loses less than two.
        key = (raw_frame.shape[1], raw_frame.shape[0])
        if self._fused_key != key:
            self._build_fused_map(key)
        return cv2.remap(raw_frame, self._fused_x, self._fused_y,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=0)

    def _build_fused_map(self, size):
        """Compose lens undistortion with the play-area homography."""
        self.lens._ensure_maps(size)
        pa = self.playarea
        self._fused_x = cv2.warpPerspective(
            self.lens._map1.astype(np.float32), pa.H, (pa.out_w, pa.out_h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
            borderValue=-1)
        self._fused_y = cv2.warpPerspective(
            self.lens._map2.astype(np.float32), pa.H, (pa.out_w, pa.out_h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
            borderValue=-1)
        self._fused_key = size

    def build_pipeline(self, **pipeline_kw):
        if self.playarea is None:
            raise RuntimeError("play-area is not calibrated yet -- cannot "
                              "build a pipeline without a known scale")
        if self.codebook is None:
            raise RuntimeError("CalibrationSession needs a codebook to build a pipeline")
        pipe = Pipeline(self.geom, self.codebook, self.playarea.px_per_mm, **pipeline_kw)
        pipe.detector.max_resid_frac = self.detector.max_resid_frac
        pipe.matcher.min_peak = self.detector.min_peak
        pipe.matcher.min_margin = self.detector.min_margin
        return pipe

    def status(self):
        out = {
            "lens": {"calibrated": self.lens is not None,
                    "rms_error": self.lens.rms_error if self.lens else None},
            "playarea": None,
            "detector": {"calibrated": bool(self.detector.measured),
                        "min_peak": self.detector.min_peak,
                        "min_margin": self.detector.min_margin},
            # The marker size the detector is looking for, in millimetres.
            #
            # Surfaced because it is an assumption the tracker cannot
            # check for itself and the operator cannot see: the geometry
            # is fixed in code while the artwork generator takes a
            # --base-mm, so markers printed or scaled to any other size
            # would be hunted for at the wrong radius, and the only
            # symptom is that everything decodes a bit worse. A number
            # on screen can at least be compared with a ruler.
            "marker": {
                "printed_d_mm": self.geom.base_d_mm,
                "det_ring_centreline_r_mm": self.geom.r_out
                                            - self.geom.det_ring_mm / 2.0,
                "n_chips": self.geom.n_chips,
            },
        }
        if self.playarea is not None:
            out["playarea"] = {
                "calibrated": True,
                "width_mm": self.playarea.width_mm, "height_mm": self.playarea.height_mm,
                "px_per_mm": self.playarea.px_per_mm,
                # Surfaced so the dashboard can show the orientation
                # rather than leaving it to be inferred from whether
                # positions look right.
                "flip_180": self.playarea.flip_180,
                **self.playarea.coverage_summary(self.geom),
            }
        else:
            out["playarea"] = {"calibrated": False}
        return out
