"""Tracker behaviour tests, written against v1's actual field failures.

Each test names the v1 symptom it is guarding against, so a future
regression is recognisable as "that bug is back" rather than just a
failing assertion.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from tracker.vision.geometry import RingGeometry
from tracker.vision.track import Tracker

GEOM = RingGeometry()
PX_MM = 3.2


def mk(x, y):
    return {"x": x, "y": y, "px_per_mm": PX_MM}


def test_identity_survives_occlusion_gap():
    """v1 symptom: a token that was briefly hidden lost its id and had to
    be re-identified from scratch."""
    tr = Tracker(GEOM, PX_MM)
    t = 0.0
    for _ in range(5):                       # establish
        tr.step([mk(100, 100)], [(3, 0.5)], now=t); t += 1 / 15
    assert tr.step([mk(100, 100)], [(3, 0.5)], now=t)[0].marker_id == 3
    # 15 frames fully occluded: nothing detected at all
    for _ in range(15):
        t += 1 / 15
        tr.step([], [], now=t)
    # Reappears, but too blurred to decode. It must NOT be published off
    # an unidentified blob -- that is what was measured putting reported
    # tokens on hands and shadows (2.1% of everything published on the
    # occlusion clip). The track must still be ALIVE and still hold its
    # id, which is the property this test actually exists for: v1 threw
    # the identity away and had to re-identify from scratch.
    t += 1 / 15
    out = tr.step([mk(104, 101)], [(None, 0.0)], now=t)
    assert out == [], \
        f"published a token from a blob that never identified itself: {out}"
    alive = [x for x in tr.tracks if x.marker_id == 3]
    assert len(alive) == 1, f"identity lost across occlusion: {tr.tracks}"
    key_before = alive[0].key

    # The moment it reads as itself again it is published immediately,
    # on the SAME track -- no re-acquisition delay, no new id.
    t += 1 / 15
    out = tr.step([mk(104, 101)], [(3, 0.5)], now=t)
    assert len(out) == 1 and out[0].marker_id == 3, \
        f"did not re-publish on the first confirmed frame: {out}"
    assert out[0].key == key_before, "re-identified as a new track instead of resuming"
    print("  identity survives a 1s occlusion gap; nothing published until "
          "it identifies itself again, then instantly on the same track")


def test_undecodable_blob_never_becomes_a_token():
    """v1 symptom: lamp bases, bottle caps and motion-blur artefacts became
    visible 'phantom' tokens (the trail of red ghost disks)."""
    tr = Tracker(GEOM, PX_MM)
    t = 0.0
    for _ in range(40):
        tr.step([mk(300 + t * 20, 200)], [(None, 0.0)], now=t)
        t += 1 / 15
    assert tr.step([mk(400, 200)], [(None, 0.0)], now=t) == [], \
        "an object that never decoded was reported as a token"
    print("  blobs that never decode are never reported (no phantoms)")


def test_two_tokens_crossing_do_not_swap():
    """v1 symptom: token 2 'stole' token 3's id when they passed close."""
    tr = Tracker(GEOM, PX_MM)
    t = 0.0
    for _ in range(6):                       # establish both
        tr.step([mk(100, 200), mk(400, 200)], [(1, 0.5), (5, 0.5)], now=t)
        t += 1 / 15
    # they approach, cross, and separate; decoding fails mid-crossing
    for k in range(14):
        xa, xb = 100 + k * 20, 400 - k * 20
        dec = [(1, 0.4), (5, 0.4)] if k < 4 or k > 9 else [(None, 0.0)] * 2
        tr.step([mk(xa, 200), mk(xb, 200)], dec, now=t)
        t += 1 / 15
    out = {o.marker_id: o.pos[0] for o in tr.step(
        [mk(380, 200), mk(120, 200)], [(1, 0.4), (5, 0.4)], now=t)}
    assert set(out) == {1, 5}, f"ids corrupted while crossing: {out}"
    assert out[1] > out[5], f"ids swapped during crossing: {out}"
    print("  two tokens crossing keep their own ids (no id theft)")


def test_no_duplicate_identity():
    """v1 symptom: two tracks simultaneously claimed one id, and the
    display flickered between them."""
    tr = Tracker(GEOM, PX_MM)
    t = 0.0
    for _ in range(6):
        tr.step([mk(100, 100)], [(2, 0.6)], now=t); t += 1 / 15
    for _ in range(6):
        out = tr.step([mk(100, 100), mk(400, 400)], [(2, 0.6), (2, 0.3)], now=t)
        t += 1 / 15
    ids = [o.marker_id for o in out]
    assert len(ids) == len(set(ids)), f"same id held by two tracks: {ids}"
    assert 2 in ids
    print("  one identity is never held by two tracks at once")


def test_fast_motion_keeps_track():
    """v1 symptom: 'moving faster makes it re-identify' -- the track was
    lost because the catchment could not keep up."""
    tr = Tracker(GEOM, PX_MM)
    t, x = 0.0, 100.0
    for _ in range(5):
        tr.step([mk(x, 200)], [(4, 0.5)], now=t); t += 1 / 15; x += 4
    keys = set()
    for _ in range(20):                      # ~55px/frame = fast drag
        out = tr.step([mk(x, 200)], [(4, 0.5)], now=t)
        if out:
            keys.add(out[0].key)
        t += 1 / 15
        x += 55
    assert len(keys) == 1, f"track was broken and recreated {len(keys)} times"
    print("  a fast drag stays on one continuous track")


# One frame of a 150mm/s drag at 10fps: 15mm, or 48px at this scale.
# Comfortably outside still_tol_mm (4mm = 12.8px), which matters -- a
# smaller step is absorbed by the stationary still-hold path and never
# reaches the motion-tracking code these tests are about.
STEP = 48.0


def _establish(tr, x, y, mid=4, n=6, t0=0.0, dt=1/15):
    """Gets a confirmed, published track going at (x, y)."""
    t = t0
    for _ in range(n):
        tr.step([mk(x, y)], [(mid, 0.6)], now=t)
        t += dt
    return t


def test_motion_tracking_keeps_a_moving_token_reporting():
    """The symptom this exists for: a token being dragged whose CODE is
    unreadable stops being reported at all, so a drag arrives as a freeze
    and then a jump when it stops. The ring is still detected the whole
    time -- it was simply discarded for lack of a decode."""
    dt = 1 / 10                              # the server's real frame rate
    got = {}
    for motion in (False, True):
        tr = Tracker(GEOM, PX_MM, motion_track=motion)
        x, y = 100.0, 200.0
        t = _establish(tr, x, y, dt=dt)
        # The drag starts while the code is still readable, which is what
        # actually happens: decode holds to ~300mm/s even on a long
        # exposure, so a token is moving and decoding for several frames
        # before blur takes the code away. Those frames are what give the
        # filter a velocity -- see
        # test_motion_tracking_needs_a_velocity_to_latch_onto for why that
        # matters.
        for _ in range(3):
            x += STEP
            tr.step([mk(x, y)], [(4, 0.6)], now=t)
            t += dt
        reported = 0
        for _ in range(12):                  # still dragging, now unread
            x += STEP
            out = tr.step([mk(x, y)], [(None, 0.0)], now=t)
            if out and out[0].misses == 0:
                reported += 1
            t += dt
        got[motion] = reported
    assert got[True] >= 10, \
        f"motion tracking on: only {got[True]}/12 frames reported"
    assert got[False] <= 1, \
        f"motion tracking off: {got[False]}/12 reported, expected ~0"
    print(f"  a dragged token with an unreadable code reports "
          f"{got[True]}/12 frames with motion tracking on, "
          f"{got[False]}/12 with it off")


def test_motion_tracking_moves_the_token_to_the_right_place():
    """Reporting continuously only helps if the positions are right. They
    come from the detected ring, so they should follow the drag rather
    than an extrapolation."""
    dt = 1 / 10
    tr = Tracker(GEOM, PX_MM, motion_track=True)
    x, y = 100.0, 200.0
    t = _establish(tr, x, y, dt=dt)
    for _ in range(3):                       # build a velocity, decoding
        x += STEP
        tr.step([mk(x, y)], [(4, 0.6)], now=t)
        t += dt
    worst = 0.0
    for _ in range(12):
        x += STEP
        out = tr.step([mk(x, y)], [(None, 0.0)], now=t)
        if out and out[0].misses == 0:
            rx, ry = out[0].report_pos
            worst = max(worst, float(np.hypot(rx - x, ry - y)) / PX_MM)
        t += dt
    assert worst < 4.0, f"reported position drifted {worst:.1f}mm from the ring"
    print(f"  reported positions stay within {worst:.2f}mm of the detected ring")


def test_motion_tracking_cannot_capture_a_stationary_token():
    """The regression this must not reintroduce. An earlier rule let any
    nearby undecodable blob move a track, and hands reaching in dragged
    tokens onto themselves. The gate here is the token ALREADY MOVING, so
    for a still token the path must never engage."""
    dt = 1 / 10
    tr = Tracker(GEOM, PX_MM, motion_track=True)
    x, y = 100.0, 200.0
    t = _establish(tr, x, y, dt=dt)
    for _ in range(8):                       # a hand, 40px away, no decode
        tr.step([mk(x + 40.0, y)], [(None, 0.0)], now=t)
        t += dt
    live = [tk for tk in tr.tracks if tk.marker_id == 4]
    assert live, "the real track was dropped entirely"
    moved = abs(live[0].pos[0] - x) / PX_MM
    assert moved < 3.0, \
        f"a stationary token was dragged {moved:.1f}mm toward an undecodable blob"
    print(f"  a still token is not captured by a blob beside it "
          f"(moved {moved:.2f}mm)")


def test_motion_tracking_never_reinforces_an_identity():
    """An unread frame may carry an identity forward but must never make
    the system MORE sure of it, or a long unread drag would end up more
    confident than a decoded one."""
    dt = 1 / 10
    tr = Tracker(GEOM, PX_MM, motion_track=True)
    x, y = 100.0, 200.0
    t = _establish(tr, x, y, dt=dt)
    for _ in range(3):                       # build a velocity, decoding
        x += STEP
        tr.step([mk(x, y)], [(4, 0.6)], now=t)
        t += dt
    tk = [k for k in tr.tracks if k.marker_id == 4][0]
    before = tk.evidence.get(4, 0.0)
    for _ in range(10):
        x += STEP
        tr.step([mk(x, y)], [(None, 0.0)], now=t)
        t += dt
    after = tk.evidence.get(4, 0.0)
    assert after <= before + 1e-9, \
        f"evidence for id 4 grew on unread frames: {before} -> {after}"
    print(f"  unread frames carry an identity without strengthening it "
          f"({before:.2f} -> {after:.2f})")


def test_identity_fresh_separates_the_two_questions():
    """coasting answers 'is the position real'. identity_fresh answers
    'was the code read'. A moving token routinely has the first true and
    the second false, and a consumer needs to tell them apart."""
    from tracker.vision.pipeline import Pipeline
    from tracker.vision.codebook import load_codebook
    dt = 1 / 10
    tr = Tracker(GEOM, PX_MM, motion_track=True)
    pipe = Pipeline(GEOM, load_codebook(n_ids=6), PX_MM)
    pipe.tracker = tr
    x, y = 100.0, 200.0
    t = _establish(tr, x, y, dt=dt)
    rows = pipe.tokens_mm(tr.step([mk(x, y)], [(4, 0.6)], now=t))
    t += dt
    assert rows and rows[0]["identity_fresh"] is True
    assert rows[0]["coasting"] is False
    for _ in range(3):                       # build a velocity, decoding
        x += STEP
        tr.step([mk(x, y)], [(4, 0.6)], now=t)
        t += dt
    x += STEP
    rows = pipe.tokens_mm(tr.step([mk(x, y)], [(None, 0.0)], now=t))
    assert rows, "a moving token with an unread code was not reported"
    assert rows[0]["coasting"] is False, "the position IS measured"
    assert rows[0]["identity_fresh"] is False, "the code was NOT read"
    print("  identity_fresh and coasting report independently")


def test_motion_tracking_needs_a_velocity_to_latch_onto():
    """A KNOWN and accepted limitation, pinned so it cannot be mistaken
    for a bug later.

    The gate for accepting an unread ring is that the token is ALREADY
    moving, which is exactly what stops a hand reaching in beside a still
    token from capturing it. The cost is a chicken-and-egg case: if a
    token goes from stationary to unreadable in the SAME frame, there is
    no velocity yet to open the gate, nothing is accepted, and no velocity
    ever accumulates.

    This does not bite in practice, because that is not how a drag looks.
    Decode holds to ~300mm/s even on a 1/30s exposure (measured against
    ground truth), so a real drag spends its first frames both moving and
    decoding, and the filter has a velocity well before blur takes the
    code. Measured on the recorded corpus at 10fps, the median reporting
    gap on `slow` fell from 400ms to 150ms and the worst on `fast` from
    2200ms to 800ms -- so the path does engage on real footage.

    Breaking the deadlock would mean accepting an unread ring on
    displacement alone, with no motion history, and that is precisely the
    rule removed earlier for dragging tokens onto hands."""
    dt = 1 / 10
    tr = Tracker(GEOM, PX_MM, motion_track=True)
    x, y = 100.0, 200.0
    t = _establish(tr, x, y, dt=dt)          # stationary, then straight to
    reported = 0                             # moving AND unreadable
    for _ in range(12):
        x += STEP
        out = tr.step([mk(x, y)], [(None, 0.0)], now=t)
        if out and out[0].misses == 0:
            reported += 1
        t += dt
    assert reported <= 2, (
        f"{reported}/12 reported -- if this now passes, the gate has been "
        f"loosened to accept an unread ring with no motion history, which "
        f"is the hand-capture regression")
    print(f"  a token that becomes unreadable the instant it starts moving "
          f"is NOT tracked ({reported}/12) -- documented limitation")


if __name__ == "__main__":
    for fn in [test_identity_survives_occlusion_gap,
               test_undecodable_blob_never_becomes_a_token,
               test_two_tokens_crossing_do_not_swap,
               test_no_duplicate_identity,
               test_fast_motion_keeps_track,
               test_motion_tracking_keeps_a_moving_token_reporting,
               test_motion_tracking_moves_the_token_to_the_right_place,
               test_motion_tracking_cannot_capture_a_stationary_token,
               test_motion_tracking_never_reinforces_an_identity,
               test_identity_fresh_separates_the_two_questions,
               test_motion_tracking_needs_a_velocity_to_latch_onto]:
        fn()
    print("\nall tracker tests passed")
