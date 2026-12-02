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

console.log(fail ? `\n  ${fail} FAILED` : "\n  all interaction checks passed");
process.exit(fail ? 1 : 0);
