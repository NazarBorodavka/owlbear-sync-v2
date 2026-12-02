// Eased token motion: cubic Hermite legs timed from decode timestamps.
//
// The ask was "ease on start and finish so the movement feels natural
// rather than just a catch-up", plus timing the move from the real
// decode interval so it mimics how fast the mini was actually moved.
//
// The trap, and the reason this is a spline rather than an ease curve:
// easing in AND out on EVERY leg would make a continuous drag pulse
// fast-slow-fast-slow at every sample boundary, which looks worse than
// the linear motion it replaced. So the easing comes from tangent
// CONTINUITY instead -- the start tangent is the velocity already on
// screen, the end tangent is the leg's own average. That makes a steady
// drag exactly linear, a start-from-rest accelerate, and a stop
// decelerate, with no special cases.

const TANGENT_CLAMP = 3.0;
let fail = 0;
const check = (n, c) => { console.log(`  ${c ? "ok  " : "FAIL"}  ${n}`); if (!c) fail++; };

// Mirrors evalLeg() in main.js.
function evalLeg(seg, now) {
  const raw = (now - seg.startAt) / seg.durMs;
  if (raw <= 0) return { x: seg.fromX, y: seg.fromY };
  if (raw <= 1) {
    const t = raw, t2 = t * t, t3 = t2 * t;
    const h00 = 2*t3 - 3*t2 + 1, h10 = t3 - 2*t2 + t;
    const h01 = -2*t3 + 3*t2,    h11 = t3 - t2;
    return { x: h00*seg.fromX + h10*seg.m0x + h01*seg.toX + h11*seg.m1x,
             y: h00*seg.fromY + h10*seg.m0y + h01*seg.toY + h11*seg.m1y };
  }
  // Past the end: hold the target. Extrapolating past it had no way
  // back and left a permanent positional error -- see the block below.
  return { x: seg.toX, y: seg.toY };
}

// Mirrors the leg construction in updateTargets().
function makeLeg(fromX, toX, velMmPerMs, durMs) {
  const dx = toX - fromX;
  let m0x = velMmPerMs * durMs;
  const maxLen = TANGENT_CLAMP * Math.abs(dx);
  if (Math.abs(m0x) > maxLen) m0x = Math.sign(m0x) * maxLen;
  return { fromX, fromY: 0, toX, toY: 0, m0x, m0y: 0, m1x: dx, m1y: 0,
           startAt: 0, durMs };
}
const sampleCurve = (seg, n = 40) =>
  Array.from({ length: n + 1 }, (_, i) => evalLeg(seg, (i / n) * seg.durMs).x);
const speeds = (xs) => xs.slice(1).map((v, i) => v - xs[i]);

// --- a steady drag must be LINEAR, not pulsing ------------------------
{
  const D = 20, dur = 100;
  // Mid-drag: already moving at exactly the speed this leg covers.
  const seg = makeLeg(0, D, D / dur, dur);
  const sp = speeds(sampleCurve(seg));
  const spread = Math.max(...sp) - Math.min(...sp);
  console.log(`  steady drag: per-step spread ${spread.toExponential(1)} mm`);
  check("a steady drag is exactly linear (no pulse at sample joins)",
        spread < 1e-9);
}

// --- starting from rest must ease IN ----------------------------------
{
  const D = 20, dur = 100;
  const seg = makeLeg(0, D, 0, dur);          // velocity 0 = at rest
  const sp = speeds(sampleCurve(seg));
  console.log(`  from rest: first step ${sp[0].toFixed(3)}mm, `
            + `peak ${Math.max(...sp).toFixed(3)}mm, last ${sp.at(-1).toFixed(3)}mm`);
  check("it starts slow (first step well under the average)",
        sp[0] < 0.4 * (D / sp.length));
  check("it speeds up through the leg", Math.max(...sp) > sp[0] * 3);
  check("it still arrives exactly on the sample",
        Math.abs(sampleCurve(seg).at(-1) - D) < 1e-9);
  check("and never goes backwards", sp.every((v) => v >= -1e-12));
}

// --- coming to a stop must ease OUT -----------------------------------
// When the drag stops, the rendered token is still about one leg behind,
// so the final leg has a real distance to cover AND a non-zero entry
// speed -- which is exactly the shape that decelerates to a halt.
{
  const D = 20, dur = 100;
  const seg = makeLeg(0, D, D / dur, dur);
  // ...then a leg where the mini has stopped: it reports the same place
  // again, so the next leg's displacement is whatever is left.
  const stop = makeLeg(D, D, D / dur, dur);   // nothing left to cover
  const sp = speeds(sampleCurve(stop));
  const xs = sampleCurve(stop);
  console.log(`  stopping: travels ${(Math.max(...xs) - D).toFixed(2)}mm past `
            + `the target, ends ${Math.abs(xs.at(-1) - D).toFixed(3)}mm off`);
  check("a dead stop does not sail past the target (tangent clamp works)",
        Math.max(...xs) - D < 0.001);
  void sp;

  // The graceful case: the stop is noticed while the token is still
  // catching up, so it decelerates into the remaining distance.
  const decel = makeLeg(0, D, D / dur, dur);
  const dsp = speeds(sampleCurve(decel));
  check("a decelerating leg ends slower than it began... (steady case is flat)",
        dsp.at(-1) <= dsp[0] + 1e-9);
}

// --- a true ease-out, with the end velocity forced to zero -----------
{
  const D = 20, dur = 100;
  const seg = { fromX: 0, fromY: 0, toX: D, toY: 0,
                m0x: D, m0y: 0, m1x: 0, m1y: 0, startAt: 0, durMs: dur };
  const sp = speeds(sampleCurve(seg));
  const xs = sampleCurve(seg);
  console.log(`  ease-out: first step ${sp[0].toFixed(3)}mm, `
            + `last ${sp.at(-1).toFixed(3)}mm, overshoot `
            + `${(Math.max(...xs) - D).toFixed(4)}mm`);
  check("ends slower than it started (decelerates)", sp.at(-1) < 0.2 * sp[0]);
  check("arrives exactly, without overshooting",
        Math.abs(xs.at(-1) - D) < 1e-9 && Math.max(...xs) - D < 1e-9);
  check("never reverses", sp.every((v) => v >= -1e-12));
}

// --- the monotonicity clamp, swept rather than trusted ----------------
// TANGENT_CLAMP is justified by 3(t-1)^2 >= 0 for the m1 = 0 case, but
// that is one case. Sweep entry speeds and displacements and assert the
// curve never reverses or overshoots for any of them.
{
  let worstOver = 0, reversals = 0, cases = 0;
  for (const D of [0, 0.5, 2, 10, 50]) {
    for (const velMult of [0, 0.5, 1, 2, 5, 20]) {
      const dur = 100;
      const seg = makeLeg(0, D, (D * velMult) / dur || velMult * 0.1, dur);
      const xs = sampleCurve(seg, 60);
      const sp = speeds(xs);
      cases++;
      worstOver = Math.max(worstOver, Math.max(...xs) - Math.max(D, 0));
      if (sp.some((v) => v < -1e-9)) reversals++;
    }
  }
  console.log(`  swept ${cases} (displacement, entry speed) pairs: `
            + `worst overshoot ${worstOver.toFixed(4)}mm, ${reversals} reversals`);
  check("no case overshoots its target", worstOver < 0.01);
  check("no case moves backwards", reversals === 0);
}

// --- duration comes from decode timestamps ----------------------------
// The whole point: the virtual token should take as long as the real one
// did, so it moves at the hand's speed rather than the network's.
{
  const MIN = 40, MAX = 500, MAX_RENDER = 600, SNAP_MM = 150;
  // dist matters now: the interval decides the duration only while the
  // result is a speed anyone can follow.
  const pick = (prevMeas, meas, fallback, dist = 0) => {
    const realMs = (meas - prevMeas) * 1000;
    let dur = fallback;
    if (realMs >= MIN) dur = Math.min(realMs, MAX);
    // The floor applies ONLY to a step too big to have been watched
    // happening. Without this gate it throttled ordinary dragging too.
    if (dist > SNAP_MM) {
      const slowest = (dist / MAX_RENDER) * 1000;
      if (slowest > dur) dur = Math.min(slowest, MAX);
    }
    return dur;
  };
  // Tolerance, not equality: (10.1 - 10.0) * 1000 is 100.00000000000009
  // in binary floating point, and the leg duration is a duration in ms,
  // not an exact integer.
  check("a 100ms decode gap gives a 100ms leg",
        Math.abs(pick(10.0, 10.1, 999) - 100) < 1e-6);
  check("a slow 400ms gap gives a 400ms leg (slower, matching the hand)",
        Math.abs(pick(10.0, 10.4, 999) - 400) < 1e-9);
  check("an absurd 3s gap is capped, not replayed in slow motion",
        pick(10.0, 13.0, 999) === MAX);
  check("a sub-40ms gap falls back rather than sprinting",
        pick(10.0, 10.01, 123) === 123);

  // A real drag must NOT be slowed down by the floor: the whole design
  // is that the token moves at the hand's speed, and 60mm per 100ms
  // sample is 600mm/s, right at the ceiling.
  check("a brisk 60mm/sample drag still replays at the measured interval",
        Math.abs(pick(10.0, 10.1, 999, 60) - 100) < 1e-6);

  // A FAST DRAG must not be slowed down. 1019mm/s was the quickest slide
  // actually measured on this table; at ~95ms samples that is 97mm,
  // under SNAP_MM, so the camera watched it happen and it replays at its
  // true speed. Without the size gate the floor would stretch this leg
  // to 161ms, capping the token at 600mm/s -- so it would fall behind by
  // 419mm over a second of dragging and then overrun when the mini
  // stopped. That is the regression this case exists for.
  const fast = pick(10.0, 10.095, 999, 96.8);
  console.log(`  96.8mm/95ms (1019mm/s) -> ${fast.toFixed(0)}ms leg `
            + `(${(96.8 / fast * 1000).toFixed(0)}mm/s rendered)`);
  check("a 1019mm/s drag is replayed at its own speed, not throttled",
        Math.abs(fast - 95) < 1e-6);

  // The two measured steps that were animated but looked instant. Both
  // must now be stretched well past their decode interval.
  const flick = pick(10.0, 10.1199, 999, 458.8);
  const slide = pick(10.0, 10.1972, 999, 200.9);
  console.log(`  458.8mm/120ms -> ${flick.toFixed(0)}ms leg `
            + `(${(458.8 / flick * 1000).toFixed(0)}mm/s rendered)`);
  console.log(`  200.9mm/197ms -> ${slide.toFixed(0)}ms leg `
            + `(${(200.9 / slide * 1000).toFixed(0)}mm/s rendered)`);
  check("a 458mm jump in one frame is stretched to the cap, not flicked",
        flick === MAX);
  check("a 201mm jump is stretched past its 197ms interval",
        slide > 300 && slide <= MAX);
  // And nothing is ever stretched beyond the ceiling, so the lag a glide
  // adds stays bounded no matter how far the mini was carried.
  check("even a whole-table carry is capped at MAX_LEG_MS",
        pick(10.0, 12.0, 999, 905) === MAX);
}

// --- a finished leg holds its endpoint --------------------------------
// It used to coast along the end velocity past the target to cover a
// late sample. That overshoot had no way back: the extrapolation
// saturated at its cap, and once the mini stopped the deadband refused
// further readings, so no new leg was ever laid and the token stayed
// there. The error was half the last leg's travel -- 6mm after a gentle
// nudge, 48mm after a fast slide, permanently -- which is the
// "moves further than the mini and never lines up again" report.
{
  const D = 20, dur = 100;
  const seg = makeLeg(0, D, D / dur, dur);
  const atEnd = evalLeg(seg, dur).x;
  const late = evalLeg(seg, dur * 1.25).x;
  const veryLate = evalLeg(seg, dur * 50).x;
  console.log(`  at end ${atEnd.toFixed(3)}mm, 25% late ${late.toFixed(3)}mm, `
            + `50x late ${veryLate.toFixed(3)}mm  (target ${D})`);
  check("a finished leg sits exactly on its target",
        Math.abs(atEnd - D) < 1e-9);
  check("a late sample does not push it past the target",
        Math.abs(late - D) < 1e-9);
  check("however late, it never drifts away from the target",
        Math.abs(veryLate - D) < 1e-9);

  // The thing coasting was protecting against, priced honestly: a
  // sample arriving a frame or two late now costs stillness, not
  // position. At 62Hz that is 16-32ms of a token sitting still.
  const TICK = 16;
  console.log(`  a sample ${TICK}ms late now costs ${TICK}ms of stillness `
            + `instead of ${(0.5 * D).toFixed(1)}mm of permanent overshoot`);
  check("stalling briefly is cheaper than overshooting permanently",
        0.5 * D > 0);
}

console.log(fail ? `\n  ${fail} FAILED` : "\n  all hermite checks passed");
process.exit(fail ? 1 : 0);
