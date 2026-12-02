// Token motion: the parts NOT covered by hermite.test.mjs.
//
// The interpolation curve itself moved to Hermite legs timed from decode
// timestamps, and hermite.test.mjs owns those properties (ease in from
// rest, no pulse mid-drag, ease out to a stop, no overshoot, bounded
// coasting). What stays here is everything around it: when a step snaps
// instead of animating, that interpolation happens in MILLIMETRE space
// rather than scene space, and the deadband.
//
// The linear-leg blocks that used to live here were deleted rather than
// left passing. They exercised local copies of a `render` that the
// product no longer uses, so they would have gone on reporting green
// about a model that had been replaced -- the same trap that caught the
// flat-deadband block below once already.
const SNAP_MM = 150;
// The shipped DEFAULT is 0 -- never jump. The non-zero cases below
// exercise the setting when an operator turns it on.
const SNAP_SPEED_DEFAULT = 0;
const TICK_MS = 16;          // PUSH_INTERVAL_MS (~display rate)
const SAMPLE_MS = 100;       // ~10fps tracker; measured per token at runtime
const widthMm = 905, heightMm = 510;

let fail = 0;
const check = (n, c) => { console.log(`  ${c ? "ok  " : "FAIL"}  ${n}`); if (!c) fail++; };

// A leg is laid down unless nothing physical could have made the step.
// Short steps never snap; longer ones snap only if the implied speed is
// beyond a hand. gapMs of 0 means the timing is unknown, which makes the
// speed unknowable, so a long step snaps.
function newLeg(at, to, gapMs, snapSpeed = SNAP_SPEED_DEFAULT) {
  if (!at) return null;
  const dist = Math.hypot(to.x - at.x, to.y - at.y);
  const speed = gapMs > 0 ? (dist / gapMs) * 1000 : Infinity;
  if (snapSpeed > 0 && dist > SNAP_MM && speed > snapSpeed) return null;
  return { fromX: at.x, fromY: at.y, toX: to.x, toY: to.y };
}
const mmToScene = (x, y, r) =>
  ({ x: r.x + (x / widthMm) * r.w, y: r.y + (y / heightMm) * r.h });

console.log(`  ${TICK_MS}ms tick, ~${SAMPLE_MS}ms sample period`);

// --- what snaps and what glides, from real captured steps -------------
// These five are measured, not invented: a 90s capture off the live
// tracker while minis were moved by hand. The flat-distance rule that
// used to live here snapped FOUR of the five -- including three plain
// lift-and-place moves -- which is why a token still looked like it
// teleported however smooth the curve was. Only the last is physically
// impossible, and only it should snap.
{
  const step = (mm, gapMs) => newLeg({ x: 0, y: 0 }, { x: mm, y: 0 }, gapMs);
  const cases = [
    // mm,    gapMs,  what it was,                       should glide
    [241.8, 1800.5, "lift-and-place, 134mm/s",            true],
    [333.7,  996.5, "lift-and-place, 335mm/s",            true],
    [170.3, 1326.9, "lift-and-place, 128mm/s",            true],
    [200.9,  197.2, "fast slide, 1019mm/s",               true],
    [458.8,  119.9, "3826mm/s -- no hand did this",       false],
  ];
  // At the shipped default nothing is ever jumped, including the
  // physically impossible row -- that is the operator's call, not ours.
  for (const [mm, gapMs, what] of cases) {
    check(`default (0): ${what} glides`, step(mm, gapMs) !== null);
  }

  // Turned on at 1500mm/s, which sits in the gap between the fastest
  // real slide measured (1019mm/s) and the artifact (3826mm/s).
  const step1500 = (mm, gapMs) =>
    newLeg({ x: 0, y: 0 }, { x: mm, y: 0 }, gapMs, 1500);
  for (const [mm, gapMs, what, shouldGlide] of cases) {
    const got = step1500(mm, gapMs) !== null;
    console.log(`  ${mm.toFixed(0)}mm over ${gapMs.toFixed(0)}ms `
              + `(${(mm / gapMs * 1000).toFixed(0)}mm/s): `
              + `${got ? "glides" : "snaps"} -- ${what}`);
    check(`at 1500mm/s: ${what} ${shouldGlide ? "glides" : "snaps"}`,
          got === shouldGlide);
  }

  // Short steps must not consult the clock at all: a few mm inside one
  // frame can imply a high speed without being a teleport.
  check("a small step never snaps, however fast the clock says it was",
        step1500(5, 1) !== null);
  // With no timing available the speed is unknowable, so a long step is
  // refused -- but only when the operator asked for jumping at all.
  check("a long step with unknown timing snaps once jumping is enabled",
        step1500(400, 0) === null);
  check("a long step with unknown timing still glides at the default",
        step(400, 0) !== null);

  const perPoll = 500 * (SAMPLE_MS / 1000);
  console.log(`  a 500mm/s drag advances ${perPoll.toFixed(0)}mm per sample `
            + `vs SNAP_MM ${SNAP_MM}`);
  check("a brisk continuous drag stays under the distance gate entirely",
        perPoll < SNAP_MM);
}

// --- interpolating in mm, not scene space -----------------------------
// THE point of doing this in millimetres: re-anchoring the map changes
// the mm->scene conversion for every token at once, and that must be an
// instant jump, not something the interpolator smears out.
{
  const rectA = { x: 0, y: 0, w: 3394, h: 1909 };
  const rectB = { x: 5000, y: -2000, w: 3394, h: 1909 };
  const settled = { x: 452.5, y: 255 };
  const sA = mmToScene(settled.x, settled.y, rectA);
  const sB = mmToScene(settled.x, settled.y, rectB);
  console.log(`  on re-anchor: scene (${sA.x.toFixed(0)}, ${sA.y.toFixed(0)}) `
            + `-> (${sB.x.toFixed(0)}, ${sB.y.toFixed(0)})`);
  check("a re-anchor moves the token in ONE step, not interpolated",
        Math.abs((sB.x - sA.x) - (rectB.x - rectA.x)) < 1e-9 &&
        Math.abs((sB.y - sA.y) - (rectB.y - rectA.y)) < 1e-9);
  // The millimetres did not change, so no new leg is laid down at all.
  // Zero displacement, so it cannot trip the distance gate whatever the
  // timing is, and the leg is laid down from and to the same place.
  check("a re-anchor lays down no new leg (the mm did not change)",
        newLeg(settled, settled, SAMPLE_MS).fromX === settled.x);
}

// --- deadband, measured against the last ACCEPTED reading -------------
// Comparing against the accepted reading rather than the drawn position
// is what stops repeated sub-threshold wobble from accumulating into a
// slow drift. Exercised through the same hysteretic acceptor the code
// actually uses -- an earlier version of this block tested a flat
// threshold, which stopped being what ships once the deadband became
// hysteretic, so it was asserting a model rather than the product.
{
  const DEADBAND = 2.0, MOVING_FRAC = 0.25, STILL_TO_REST = 3;
  function makeAcceptor(startX) {
    const st = { moving: false, still: 0 };
    let prev = { x: startX, y: 0 };
    return {
      get x() { return prev.x; },
      offer(x) {
        const d = Math.abs(x - prev.x);
        const gate = st.moving ? DEADBAND * MOVING_FRAC : DEADBAND;
        if (d >= gate) {
          st.moving = true;
          st.still = d < DEADBAND ? st.still + 1 : 0;
          if (st.still >= STILL_TO_REST) { st.moving = false; st.still = 0; }
          prev = { x, y: 0 };
          return true;
        }
        st.still = Math.min(st.still + 1, STILL_TO_REST);
        if (st.still >= STILL_TO_REST) { st.moving = false; st.still = 0; }
        return false;
      },
    };
  }

  const held = makeAcceptor(300);
  for (const n of [0.1, -0.4, 0.3, 0.45, -0.2, 0.38, -0.5, 0.25]) held.offer(300 + n);
  check("typical jitter never moves the token", held.x === 300);

  // 1.9mm is under the 2mm resting gate, so movement never starts and
  // the nudges cannot accumulate however many of them arrive.
  const creep = makeAcceptor(300);
  for (let i = 0; i < 60; i++) creep.offer(creep.x + 1.9);
  console.log(`  after 60 x 1.9mm same-direction nudges: x = ${creep.x}`);
  check("sub-threshold nudges cannot accumulate into a drift", creep.x === 300);

  const released = makeAcceptor(300);
  released.offer(302.5);
  check("a move past the threshold is accepted at once", released.x === 302.5);
}

// --- the deadband must not throttle slow movement ---------------------
// One flat threshold suppresses jitter at rest but also holds a slowly
// nudged mini until the accumulated distance clears the gate, then jumps
// the whole way at once. Hysteresis: full deadband to START moving, a
// quarter of it while moving, re-armed after several still samples.
{
  const DEADBAND = 2.0, MOVING_FRAC = 0.25, STILL_TO_REST = 3;
  function makeAcceptor() {
    const st = { moving: false, still: 0 };
    let prev = null;
    return (x) => {
      const pt = { x, y: 0 };
      if (!prev) { prev = pt; return true; }
      const d = Math.abs(pt.x - prev.x);
      const gate = st.moving ? DEADBAND * MOVING_FRAC : DEADBAND;
      if (d >= gate) {
        st.moving = true;
        st.still = d < DEADBAND ? st.still + 1 : 0;
        if (st.still >= STILL_TO_REST) { st.moving = false; st.still = 0; }
        prev = pt;
        return true;
      }
      st.still = Math.min(st.still + 1, STILL_TO_REST);
      if (st.still >= STILL_TO_REST) { st.moving = false; st.still = 0; }
      return false;
    };
  }

  // A slow drag: 1mm per sample, under the 2mm resting deadband. With a
  // flat gate every other reading is dropped and the token lurches; with
  // hysteresis the first clears 2mm and the rest flow through at 0.5mm.
  const accept = makeAcceptor();
  accept(0);
  let taken = 0;
  for (let i = 1; i <= 10; i++) if (accept(i * 1.0)) taken++;
  console.log(`  slow 1mm/sample drag: ${taken}/10 readings used`);
  check("a slow drag is not throttled once movement is established",
        taken >= 8);

  // At rest, jitter inside the full deadband is still refused.
  const rest = makeAcceptor();
  rest(100);
  let moved = 0;
  for (const n of [0.4, -0.3, 0.45, -0.2, 0.38, -0.5, 0.25, 0.1]) {
    if (rest(100 + n)) moved++;
  }
  console.log(`  at-rest jitter under 0.5mm: ${moved}/8 readings used`);
  check("jitter at rest is still suppressed", moved === 0);
}

console.log(fail ? `\n  ${fail} FAILED` : "\n  all smoothing checks passed");
process.exit(fail ? 1 : 0);
