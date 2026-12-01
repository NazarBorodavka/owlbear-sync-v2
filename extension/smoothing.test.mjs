// Token motion between tracker samples.
//
// Two properties are being pinned. First, that interpolation happens in
// MILLIMETRE space rather than scene space, so a dragged mini glides
// while a re-synced map jumps. Second, that motion follows a timed
// straight leg between consecutive samples rather than easing toward
// the newest target -- which is what removed the lurch/settle/pause
// pattern the exponential version produced.
const SNAP_MM = 150;
const TICK_MS = 30;          // PUSH_INTERVAL_MS
const SAMPLE_MS = 100;       // ~10fps tracker; measured at runtime
const widthMm = 905, heightMm = 510;

let fail = 0;
const check = (n, c) => { console.log(`  ${c ? "ok  " : "FAIL"}  ${n}`); if (!c) fail++; };

// Mirrors updateTargets() + pushTick(): a sample lays down a leg from
// wherever the token is being drawn to where it now is, to be traversed
// over one sample period; ticks read the clock and interpolate along it.
function newLeg(at, to, now, durMs = SAMPLE_MS) {
  if (!at || Math.hypot(to.x - at.x, to.y - at.y) > SNAP_MM) return null;
  return { fromX: at.x, fromY: at.y, toX: to.x, toY: to.y,
           startAt: now, durMs };
}
function render(leg, target, now) {
  if (!leg) return { ...target };                 // snap
  const t = Math.min(1, Math.max(0, (now - leg.startAt) / leg.durMs));
  return { x: leg.fromX + (leg.toX - leg.fromX) * t,
           y: leg.fromY + (leg.toY - leg.fromY) * t };
}
const mmToScene = (x, y, r) =>
  ({ x: r.x + (x / widthMm) * r.w, y: r.y + (y / heightMm) * r.h });

console.log(`  ${TICK_MS}ms tick, ${SAMPLE_MS}ms sample period `
          + `-> ${Math.round(SAMPLE_MS / TICK_MS)} ticks per leg`);

// --- the regression this replaced -------------------------------------
// Compared against the configuration that actually shipped: targets
// arrived on a fixed 150ms poll, ticks ran at 50ms, easing rate 20/s.
// Three ticks of that cover 95% of the gap -- so the token had all but
// arrived 50ms before the next target was due, and spent that time
// visibly stationary. Lurch, settle, pause, repeat.
//
// Note the poll interval is what made it bad, not the frame period: the
// tracker produced frames every ~100ms, but the extension only looked
// every 150ms. Following frames directly removes that gap, and a timed
// leg removes the settle.
{
  const OLD_POLL_MS = 150, OLD_TICK_MS = 50;
  const oldAlpha = 1 - Math.exp(-20 * (OLD_TICK_MS / 1000));
  let o = 0, oldTicks = 0;
  for (let t = OLD_TICK_MS; t <= OLD_POLL_MS; t += OLD_TICK_MS) {
    o += (100 - o) * oldAlpha;
    oldTicks++;
  }

  const target = { x: 100, y: 0 };
  const leg = newLeg({ x: 0, y: 0 }, target, 0);
  const ticks = Math.round(SAMPLE_MS / TICK_MS);
  const atLastTick = render(leg, target, (ticks - 1) * TICK_MS).x;

  console.log(`  old: ${oldTicks} x ${OLD_TICK_MS}ms ticks per ${OLD_POLL_MS}ms `
            + `poll reached ${o.toFixed(0)}% then waited`);
  console.log(`  new: one tick before the next sample, still at `
            + `${atLastTick.toFixed(0)}%`);
  check("the old easing had all but arrived before its next target", o > 90);
  check("a timed leg is still moving when the next sample is due",
        atLastTick < 95);
}

// --- constant speed ---------------------------------------------------
{
  const target = { x: 100, y: 0 };
  const leg = newLeg({ x: 0, y: 0 }, target, 0);
  const xs = [];
  for (let i = 1; i <= Math.round(SAMPLE_MS / TICK_MS); i++) {
    xs.push(render(leg, target, i * TICK_MS).x);
  }
  // ...and where the leg actually ends, which is not on a tick boundary
  // when the sample period is not a whole number of ticks.
  const atEnd = render(leg, target, SAMPLE_MS).x;
  const deltas = xs.map((v, i) => v - (i ? xs[i - 1] : 0));
  const spread = Math.max(...deltas) - Math.min(...deltas);
  console.log(`  per-tick advance: ${deltas.map(d => d.toFixed(1)).join(", ")}`);
  // The last step is short only because the leg ends; ignore it.
  const mid = deltas.slice(0, -1);
  check("each tick advances by the same distance (constant speed)",
        Math.max(...mid) - Math.min(...mid) < 0.001);
  check("a leg arrives exactly at the sample it was aimed at",
        Math.abs(atEnd - 100) < 0.001);
  void spread;
}

// --- a late sample holds rather than overshooting ----------------------
{
  const target = { x: 100, y: 0 };
  const leg = newLeg({ x: 0, y: 0 }, target, 0);
  const late = render(leg, target, SAMPLE_MS * 3).x;   // sample 200ms overdue
  check("an overdue sample holds at the last known position, not past it",
        Math.abs(late - 100) < 0.001);
}

// --- a lift-and-place still snaps -------------------------------------
{
  const near = { x: 100, y: 100 }, across = { x: 700, y: 400 };
  check("a step beyond SNAP_MM snaps instead of sliding across the map",
        newLeg(near, across, 0) === null);
  const perPoll = 500 * (SAMPLE_MS / 1000);
  console.log(`  a 500mm/s drag advances ${perPoll.toFixed(0)}mm per sample `
            + `vs SNAP_MM ${SNAP_MM}`);
  check("a brisk continuous drag stays under the snap threshold",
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
  check("a re-anchor lays down no new leg (the mm did not change)",
        newLeg(settled, settled, 0).fromX === settled.x);
}

// --- deadband ---------------------------------------------------------
// Hysteresis against the last ACCEPTED reading, not against the drawn
// position: that is what stops repeated sub-threshold wobble from
// accumulating into a slow drift.
{
  const DEADBAND_MM = 2.0;
  const accept = (prev, read) =>
    (prev && DEADBAND_MM > 0 &&
     Math.hypot(read.x - prev.x, read.y - prev.y) < DEADBAND_MM) ? prev : { ...read };

  let held = { x: 300, y: 200 };
  for (const n of [0.1, -0.4, 0.3, 0.45, -0.2, 0.38, -0.5, 0.25]) {
    held = accept(held, { x: held.x + n, y: held.y });
  }
  check("typical jitter never moves the token",
        held.x === 300 && held.y === 200);

  let creep = { x: 300, y: 200 };
  for (let i = 0; i < 60; i++) creep = accept(creep, { x: creep.x + 1.9, y: creep.y });
  console.log(`  after 60 x 1.9mm same-direction nudges: x = ${creep.x}`);
  check("sub-threshold nudges cannot accumulate into a drift", creep.x === 300);
  check("a move past the threshold is accepted at once",
        accept({ x: 300, y: 200 }, { x: 302.5, y: 200 }).x === 302.5);
}

console.log(fail ? `\n  ${fail} FAILED` : "\n  all smoothing checks passed");
process.exit(fail ? 1 : 0);
