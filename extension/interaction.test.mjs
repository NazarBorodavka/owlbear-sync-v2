// How motion is delivered to Owlbear, and when each path is used.
//
// Two channels, on purpose. OBR.interaction carries animated movement:
// its updates are applied locally at full rate and "sampled at a lower
// frequency to be sent over the network to other players", where they
// are "buffered and interpolated to ensure smooth playback" -- so the
// projector, a receiving client, gets smoothing from Owlbear itself.
// scene.items.updateItems carries jumps and commits, because an
// interaction is only a local override and a teleport has to persist.
//
// This models the routing rather than importing it: main.js is a browser
// module that imports the SDK from a CDN. So it pins the DECISIONS and
// the timing arithmetic, not the wiring -- if the dispatch in pushTick
// is rewired, this will not notice, and the live "N interactive" readout
// in the status line is what tells you the real thing is working.
const INTERACTION_EXPIRY_MS = 30000;   // Owlbear's, documented
const INTERACTION_REARM_MS = 20000;    // ours
const INTERACTION_IDLE_TICKS = 20;
const MIN_MOVE_SCENE_UNITS = 0.5;
const TICK_MS = 16;

let fail = 0;
const check = (n, c) => { console.log(`  ${c ? "ok  " : "FAIL"}  ${n}`); if (!c) fail++; };

// --- the one hard deadline --------------------------------------------
// Owlbear expires an interaction at 30s and then keeps applying updates
// LOCALLY while silently sending nothing over the network. This screen
// would look perfect while the projector froze, with nothing reporting
// it -- so the margin is the whole safety property here.
{
  check("an interaction is retired before Owlbear would expire it",
        INTERACTION_REARM_MS < INTERACTION_EXPIRY_MS);
  const margin = INTERACTION_EXPIRY_MS - INTERACTION_REARM_MS;
  console.log(`  re-arm at ${INTERACTION_REARM_MS}ms leaves ${margin}ms of margin`);
  // The re-arm costs one tick (commit, then open a fresh one next tick),
  // so the margin only has to cover that -- but a margin that is merely
  // "a tick or two" would be at the mercy of a stalled frame, a
  // backgrounded tab or a slow commit. A third of the window is slack
  // enough to survive those without being so eager that interactions
  // are churned for no reason.
  check("the margin is far larger than the tick it needs to cover",
        margin > 50 * TICK_MS);
  check("but interactions are not churned needlessly",
        INTERACTION_REARM_MS > INTERACTION_EXPIRY_MS / 2);
}

// --- routing ----------------------------------------------------------
// seg === null is updateTargets saying "this was not movement, place it"
// -- that must never go out as an interaction, or the jump would be a
// local-only override that never persists to the scene.
{
  const route = (seg, dist) => {
    if (!seg) return dist > MIN_MOVE_SCENE_UNITS ? "scene-write" : "nothing";
    if (!(dist > MIN_MOVE_SCENE_UNITS)) return "idle";
    return "interaction";
  };
  check("a jump goes out as a persisted scene write",
        route(null, 400) === "scene-write");
  check("an animated step goes out as an interaction",
        route({}, 12) === "interaction");
  check("a token at rest writes nothing at all",
        route(null, 0.1) === "nothing");
  check("a token paused mid-leg is idle, not re-written",
        route({}, 0.1) === "idle");
}

// --- idle commit ------------------------------------------------------
// An interaction must not be dropped the instant a drag pauses, or a
// hesitation mid-move would pay a full open/commit cycle; but it must
// not be held forever either, because the interaction fast path skips
// hierarchy processing, so anything attached to the token only catches
// up when it is committed.
{
  const holdMs = INTERACTION_IDLE_TICKS * TICK_MS;
  console.log(`  ${INTERACTION_IDLE_TICKS} idle ticks = ${holdMs}ms of stillness`);
  check("a brief pause mid-drag does not close the interaction",
        holdMs > 200);
  check("a token left alone commits promptly", holdMs < 1000);

  // Counting resets on movement, so a slow drag that dips below the
  // threshold between samples never accumulates its way to a close.
  let idle = 0;
  const offer = (moved) => { idle = moved ? 0 : idle + 1; return idle; };
  for (let i = 0; i < 100; i++) offer(i % 5 === 0);   // moves every 5th tick
  console.log(`  a stuttering drag reached ${idle} idle ticks of `
            + `${INTERACTION_IDLE_TICKS}`);
  check("a stuttering drag never idles out", idle < INTERACTION_IDLE_TICKS);
}

// --- one interaction for every moving token ---------------------------
// startItemInteraction takes `Item | Item[]`. The array form is the
// point: separate interactions are separate network sample streams, so
// two minis moved together could be handed to the projector at
// different moments and arrive one after the other. Batched, there is
// one stream and one snapshot.
//
// The cost of batching is that membership is part of the interaction's
// identity -- a token starting or stopping means a rebuild -- so what
// matters is that membership changes only when it genuinely has to.
{
  const batchKey = (ids) => ids.join("|");
  // Replays a sequence of per-tick "who is animating" sets and counts
  // how many rebuilds the membership rule asks for.
  function rebuilds(ticks) {
    let key = null, n = 0;
    for (const ids of ticks) {
      const want = batchKey([...ids].sort());
      if (want === "") { if (key !== null) { key = null; n++; } continue; }
      if (key !== want) { key = want; n++; }
    }
    return n;
  }

  const A = "itemA", B = "itemB", C = "itemC";

  // Two tokens moving together for ten ticks: open once, never rebuild.
  const together = Array.from({ length: 10 }, () => [A, B]);
  console.log(`  two tokens moving together for 10 ticks: `
            + `${rebuilds(together)} interaction(s)`);
  check("tokens moving together share ONE interaction, opened once",
        rebuilds(together) === 1);

  // A third joins midway: exactly one more.
  const joins = [[A, B], [A, B], [A, B, C], [A, B, C], [A, B, C]];
  console.log(`  a third token joins midway: ${rebuilds(joins)} interaction(s)`);
  check("a token joining costs exactly one rebuild", rebuilds(joins) === 2);

  // Order must not matter -- the ids are sorted, so the same set is the
  // same interaction however the token map happens to be iterated.
  const shuffled = [[A, B, C], [C, A, B], [B, C, A]];
  console.log(`  same set in three different orders: `
            + `${rebuilds(shuffled)} interaction(s)`);
  check("membership is a SET, so iteration order never rebuilds",
        rebuilds(shuffled) === 1);

  // THE fix for multi-token movement. Membership is every MAPPED token,
  // not the subset currently moving -- because the set is part of the
  // interaction's identity, so anything that changes it tears the
  // interaction down. A token crossing the movement threshold is a
  // flicker; with the moving-set as membership, every flicker rebuilt,
  // and each rebuild awaits a commit (27ms measured) while blocking the
  // reopen. One token was stable; two thrashed, which is what made
  // multi-token movement crawl and look sequential.
  function rebuildsUnderFlicker(nTokens, flickerEveryNth, ticks, membershipIsMovingSet) {
    const ids = Array.from({ length: nTokens }, (_, i) => `tok${i}`);
    const seq = [];
    for (let t = 0; t < ticks; t++) {
      // Deterministic stand-in for noise: each token drops out on its
      // own cycle, so the moving set changes constantly.
      const movingNow = ids.filter((_, i) => (t + i) % flickerEveryNth !== 0);
      seq.push(membershipIsMovingSet ? movingNow : ids);
    }
    return rebuilds(seq);
  }
  const TICKS = 600;             // ~10s at 62Hz
  for (const n of [2, 3]) {
    const bad = rebuildsUnderFlicker(n, 7, TICKS, true);
    const good = rebuildsUnderFlicker(n, 7, TICKS, false);
    console.log(`  ${n} tokens over ${TICKS} ticks: moving-set ${bad} rebuilds, `
              + `all-mapped ${good}`);
    check(`${n} moving tokens do not churn the interaction`, good === 1);
    check(`(and the moving-set rule provably did, with ${bad})`, bad > 20);
  }

  // Releasing still happens, just on stillness rather than on the set
  // changing: nothing moving for the idle grace hands the tokens back.
  const holdTicks = INTERACTION_IDLE_TICKS;
  console.log(`  released after ${holdTicks} still ticks `
            + `(${(holdTicks * TICK_MS)}ms)`);
  check("a pause shorter than the idle grace keeps the interaction",
        holdTicks * TICK_MS > 200);
  check("but a token left alone is handed back promptly",
        holdTicks * TICK_MS < 1000);
}

console.log(fail ? `\n  ${fail} FAILED` : "\n  all interaction checks passed");
process.exit(fail ? 1 : 0);
