/* Owlbear Rodeo extension: syncs physical token positions from the
 * tracker's /api/tokens into OBR scene items, with a mapping between
 * physical marker IDs and OBR item IDs that PERSISTS between sessions.
 *
 * v1's equivalent of that mapping (`tokenMapping`) was a plain in-memory
 * JS variable -- never written to OBR.scene.setMetadata or anywhere else
 * durable, so it was lost on every page reload or extension restart,
 * directly contradicting what this version is required to do. Fixed here
 * by storing the mapping IN the scene's own metadata: it travels with the
 * scene file itself (survives reload, survives re-opening the scene,
 * survives on a different machine if the scene is shared), which is the
 * correct Owlbear Rodeo mechanism for exactly this kind of durable,
 * scene-scoped state.
 */
import OBR from "https://cdn.jsdelivr.net/npm/@owlbear-rodeo/sdk@3.1.0/+esm";

// Pairing lives in ROOM metadata, keyed marker id -> token NAME.
//
// It used to be scene metadata keyed marker id -> item ID, and that was
// wrong in three separate ways, each of which on its own loses the
// mapping:
//
//   - Item ids are per-scene. Opening a different scene could never
//     match any stored id, so the pairing was dead on arrival in every
//     scene but the one it was made in.
//   - Scene metadata is per-scene too, so the pairing did not even
//     travel to the next scene to be matched.
//   - Worst, a pruner removed any entry whose id was missing from the
//     current scene and PERSISTED that. So loading a scene -- or any
//     transient items-changed event before the scene had populated --
//     silently deleted the lot. That is the "mapping is not persistent"
//     report, and the same wipe is why tokens stopped syncing while the
//     detector could still see them: the extension had nothing left to
//     push to.
//
// Keying by name and storing it on the ROOM fixes all three: a name is
// stable across scenes, the room outlives any scene, and resolution is
// recomputed from whatever items exist rather than remembered.
const ROOM_MAPPING_KEY = "com.physicaltokentracker/mappingByName";
// The projector window's PIXEL SIZE, remembered for the room.
//
// Durable because it is a property of the installation, not of a
// moment: the window only changes size when someone resizes it, while
// the rect it shows changes on every pan. So the projector's panel has
// to be open ONCE to measure this, not permanently -- after that the
// host derives the rect from this size plus the view it shares with the
// projector. The live advertisement is still preferred while that panel
// happens to be open, because a rect needs no assumptions at all.
const ROOM_PROJECTOR_PX_KEY = "com.physicaltokentracker/projectorViewportPx";
// Read only, for a one-time migration off the old location.
const LEGACY_SCENE_MAPPING_KEY = "com.physicaltokentracker/mapping";
// Only used against a server too old to support /api/tokens?since= --
// the normal path is streamLoop(), which follows the tracker frame by
// frame and needs no interval at all. Kept so a mismatched
// server/extension pair degrades to the old behaviour instead of
// spinning as fast as the network allows.
const POLL_INTERVAL_MS = 150;
// How long a long-poll may block before returning whatever it has. Only
// a keepalive: the server answers the instant a frame exists, so this
// matters only when the camera is idle or stopped.
const STREAM_WAIT_S = 5;
// Fallback sample period, used only until two samples have arrived and
// the real one can be measured.
const DEFAULT_SAMPLE_MS = 100;
// Cubic-Hermite tangent limit, as a multiple of the leg's own
// displacement. Keeps the curve MONOTONE: a tangent much larger than the
// distance it has to cover makes the token sail past its target and come
// back, which reads as a wobble. 3x is the limit where a decelerating
// leg's derivative 3(t-1)^2 just stays non-negative; the test sweeps it
// rather than taking that on trust.
const TANGENT_CLAMP = 3.0;
// How far past the end of a leg the token may keep coasting on its end
// velocity, as a fraction of the leg, when the next sample is late.
// Clamps on the leg duration taken from decode timestamps, in case two
// readings arrive with a nonsense gap (clock step, long occlusion).
const MIN_LEG_MS = 40;
const MAX_LEG_MS = 500;
// The fastest the TOKEN is ever drawn moving, whatever the camera says.
//
// A leg's duration comes from the decode interval, which is right only
// when the camera watched the whole move: the token then travels at the
// speed the mini did, which is the point. It is wrong when the camera
// saw only the two ENDS of a move. Lift a mini over a wall and set it
// down 300mm away and it reappears in the very next frame, so the
// interval says ~95ms and the token is asked to cover 300mm in 95ms --
// 3.2m/s. Measured on the real table: 458mm in 120ms, and 201mm in
// 197ms. Both of those are animated, and both are over so fast that
// they read as exactly the teleport the animation exists to replace.
//
// So a step BIGGER THAN SNAP_MM gets a floor on its duration, long
// enough to hold the rendered speed under this. The size gate is the
// whole point and was missing: applied to every leg, this capped the
// rendered speed of ordinary dragging too, so a drag faster than
// 600mm/s fell behind at the difference and then overran when the mini
// stopped. Continuous tracking never reaches SNAP_MM -- that is
// 1579mm/s at 10fps, against 1019mm/s for the fastest slide measured
// here -- so it is now replayed at the interval it was measured over,
// which is the hand's own speed.
const MAX_RENDER_MM_PER_S = 600.0;
// Padding on the FALLBACK leg duration, used only when a reading
// carries no decode timestamp (an older tracker).
//
// It was 1.2 when every leg was timed by guessing the sample period from
// arrival times: sized exactly, any late sample left the token parked on
// its endpoint, so it was padded to keep it moving. Both halves of that
// are now handled better -- a real decode interval is not a guess, and
// a leg that ends early simply holds its endpoint until the next
// sample, which at 62Hz is a frame or two of stillness. Padding every
// leg to hide lateness also MEANT 20% more lag on every leg, which is
// the opposite of what is wanted, so it is 1.0 now and only the
// fallback path sees it at all.
const LEG_HEADROOM = 1.0;
// While a token is moving, the deadband drops to this fraction of its
// resting value. See acceptReading.
const MOVING_DEADBAND_FRAC = 0.25;
// Consecutive near-stationary samples before a token counts as at rest
// again and the full deadband is re-armed.
const STILL_SAMPLES_TO_REST = 3;
// Below this, a step is always animated and the speed test below is not
// even consulted: at a ~10fps camera, continuous motion lands well
// inside it (a brisk 500mm/s drag covers ~50mm per sample), and a short
// step cannot be implausible however fast the clock says it was.
const SNAP_MM = 150.0;
// ~62Hz, i.e. display rate, which is the whole point of the number.
//
// This was 30ms on the reasoning that "three or four steps across a
// ~100ms sample segment" would read as continuous motion. Measured on
// the real table, it does not: at a 10fps camera the loop achieved
// exactly its 33Hz and got 3.2 redraws per sample, and a hand-moved mini
// still looked like it was jumping to each new reading rather than
// gliding to it. Three intermediate positions per 100ms is not motion,
// it is three jumps -- the easing curve was right the whole time and was
// simply being sampled too coarsely to be seen.
//
// 16ms doubles that to ~6 steps per sample. Going finer would be waste
// rather than improvement: nothing can be shown between display
// refreshes, and every write here is a scene update broadcast to every
// connected client. The measured cost of one is 3ms, so a 16ms tick
// leaves the loop comfortably inside its budget, and the gate below
// still means a table at rest costs nothing at all.
const PUSH_INTERVAL_MS = 16;
// Minimum gap between projector-rect reads while sync view is on.
//
// Kept separate from PUSH_INTERVAL_MS deliberately. The rect refresh is
// two SDK round trips into the parent frame, and it was running once per
// push tick -- so raising the tick rate from 50ms to 30ms for smoother
// motion silently raised that traffic by 65% as well, on the one client
// that can least afford it while a pan is in flight. Motion wants a fast
// tick; the rect only has to keep up with a hand dragging the map.
const RECT_REFRESH_MS = 50;
const MIN_MOVE_SCENE_UNITS = 0.5;
// Owlbear expires an interaction after 30s, and when it does it stops
// sending network traffic while STILL applying updates locally -- so the
// failure mode is silent and one-sided: this screen keeps moving
// perfectly while the projector quietly freezes. Nothing reports it. So
// each interaction is retired well before the cliff and replaced, rather
// than trusted to last.
const INTERACTION_REARM_MS = 20000;
// Ticks of no movement before an interaction is committed and closed.
// Not zero: a token pausing mid-drag should not drop the interaction and
// pay to re-open it a moment later. At ~62Hz this is about a third of a
// second of genuine stillness.
const INTERACTION_IDLE_TICKS = 20;
// After a failed startItemInteraction, how long before trying again.
// Without it a broken SDK call would be retried every single tick.
const INTERACTION_RETRY_MS = 500;

let trackerUrl = localStorage.getItem("trackerUrl") || "";
let trackerAuth = localStorage.getItem("trackerAuth") || "";   // "user:pass", base64'd on use
// marker id (string) -> token NAME. Durable; lives in room metadata.
let mappingByName = {};
// marker id (string) -> OBR item id. Derived, never stored: recomputed
// from mappingByName and the names of whatever is in the scene now.
let mapping = {};
let sceneItemsCache = [];
let itemById = new Map();      // id -> item, rebuilt by cacheItems
let virtualTokens = [];
let latestPhysicalTokens = [];
let playAreaMm = null;
// "scene" | "viewport" -- see pushPositions() for what each means.
// Deliberately localStorage and NOT scene metadata: it says which screen
// this particular machine should anchor to, so it is a property of the
// client, not of the shared scene. Storing it in the scene would make the
// host and the projector overwrite each other's choice.
let positionAnchor = localStorage.getItem("positionAnchor") || "scene";
// This machine drives the projector: report what it shows, and do NOT
// push token positions. Per machine, like positionAnchor above, because
// it describes which screen this computer drives. Declared here rather
// than beside the projector code because pushPositions reads it, and
// OBR.onReady may fire before a later declaration has run.
let isProjectorClient = localStorage.getItem("isProjectorClient") === "1";
// The rect most recently advertised by a projector client, if any.
let reportedProjectorRect = null;
// {w, h, at} measured on the projector client and kept for the room.
let projectorViewportPx = null;
let _lastPublishedRect = null;
let _publishTimer = null;
// Travel Mode: while true, positions are not pushed to the scene at all.
// Deliberately NOT persisted -- leaving it on across a reload would look
// exactly like a broken tracker, and it is meant to be held briefly while
// the map is repositioned, not left set.
let travelling = false;
// Deadband, in millimetres: a new reading closer than this to the last
// ACCEPTED one is ignored, so a token at rest stays put instead of
// twitching on measurement noise. Compared against the last accepted
// reading rather than the eased position, which makes it true hysteresis
// -- repeated sub-threshold wobble cannot accumulate into a drift, and
// one reading past the threshold releases it immediately.
//
// Sized against measured stationary noise: mean radial jitter
// 0.35-0.50mm, worst-case excursion 2.06mm over a 30s clip. 2mm sits
// above the mean and around the worst case, and is a twentieth of a
// token base.
let deadbandMm = parseFloat(localStorage.getItem("deadbandMm"));
if (!isFinite(deadbandMm) || deadbandMm < 0) deadbandMm = 2.0;
// Above what implied speed a big step stops being a move and becomes a
// teleport. 0 means never: always interpolate, whatever the camera says.
//
// 0 is the default because that is what the table actually wants. A
// miniature gets picked up and put down somewhere else constantly, and
// that is real movement that should glide -- the old fixed 150mm rule
// treated every one of those as a relocation and jumped the token,
// which is the entire reason motion looked broken for so long.
//
// This is NOT what makes tokens jump when the MAP moves; that is a
// separate mechanism and it needs no setting. Interpolation runs in
// millimetres, so re-anchoring the projector view changes the
// mm->scene mapping for every token at once with their millimetres
// unchanged -- no leg is laid down and they all move in one step. See
// mmToScene and the re-anchor block in smoothing.test.mjs.
let snapSpeedMmPerS = parseFloat(localStorage.getItem("snapSpeedMmPerS"));
if (!isFinite(snapSpeedMmPerS) || snapSpeedMmPerS < 0) snapSpeedMmPerS = 0;
// The scene-space rectangle the projector is throwing onto the play area:
// {x, y, w, h} in SCENE units. Scene units, not screen pixels, on purpose
// -- Owlbear's "sync view" copies POSITION AND SCALE between clients, not
// window size, so if the projector window is a different pixel size from
// the host's the two show different extents and host pixels would be the
// wrong ruler. A scene rectangle is what the projector actually covers,
// whoever captured it.
let projectorRect = null;
let syncViewActive = false;
let pollTimer = null;
let isReady = false;

function authHeaders() {
  if (!trackerAuth) return {};
  return { Authorization: "Basic " + btoa(trackerAuth) };
}

async function apiFetch(path, options = {}) {
  const url = new URL(path, trackerUrl).toString();
  // Every request gets a deadline. The streaming request deliberately
  // blocks server-side for up to STREAM_WAIT_S, so a plain fetch with no
  // timeout is indistinguishable from a dropped connection -- and the
  // stream loop would wait on it forever rather than retrying. The
  // server caps its own wait, so anything past that plus slack is a
  // genuinely dead link.
  const timeoutMs = options.timeoutMs
    ?? (STREAM_WAIT_S * 1000 + 5000);
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  let res;
  try {
    res = await fetch(url, {
      ...options,
      signal: ctrl.signal,
      headers: { ...authHeaders(), ...(options.headers || {}) },
    });
  } catch (e) {
    throw (e && e.name === "AbortError")
      ? new Error(`no response within ${(timeoutMs / 1000).toFixed(0)}s`)
      : e;
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.error || `${res.status} ${res.statusText}`);
  }
  return res.json();
}

// ---------------------------------------------------------------------
// Persistent mapping (scene metadata)
// ---------------------------------------------------------------------
async function loadMapping() {
  try {
    const meta = await OBR.room.getMetadata();
    mappingByName = { ...(meta[ROOM_MAPPING_KEY] || {}) };
    readProjectorPx(meta);
  } catch (e) {
    console.error("Failed to load token pairing from room metadata:", e);
    mappingByName = {};
  }
  await migrateLegacySceneMapping();
  resolveMapping();
}

// One-time lift of a pairing made by an older build, which stored item
// ids in scene metadata. Converted to names while the scene that owns
// those ids is still open -- after that the ids are meaningless and the
// pairing is unrecoverable, so this is the only chance to keep it.
async function migrateLegacySceneMapping() {
  let legacy;
  try {
    const sceneMeta = await OBR.scene.getMetadata();
    legacy = sceneMeta[LEGACY_SCENE_MAPPING_KEY];
  } catch (e) {
    return;                       // no scene open; nothing to migrate
  }
  if (!legacy || typeof legacy !== "object") return;
  let changed = false;
  for (const [markerId, itemId] of Object.entries(legacy)) {
    if (mappingByName[markerId]) continue;        // newer pairing wins
    const item = itemById.get(itemId);
    const name = item && itemName(item);
    if (name) {
      mappingByName[markerId] = name;
      changed = true;
    }
  }
  if (changed) {
    console.info("Migrated token pairing from scene ids to room names.");
    saveMappingDebounced();
  }
}

// An item's display name. Owlbear tokens carry both a plain `name` and,
// for text items, `text.plainText`; the mapping UI and the tracker both
// mean "what it is called on screen", so prefer whichever is set.
function itemName(item) {
  return (item.text && item.text.plainText) || item.name || "";
}

// Recomputes marker id -> item id from the durable name pairing and
// whatever items the scene currently holds.
//
// Derived rather than stored, which is the key change: a name that
// matches nothing right now simply does not resolve this frame, and
// resolves again the moment a matching token exists. Nothing is ever
// deleted on the strength of a scene not having loaded yet.
function resolveMapping() {
  const byName = new Map();
  for (const vt of virtualTokens) {
    const n = itemName(vt).trim().toLowerCase();
    if (n && !byName.has(n)) byName.set(n, vt.id);   // first wins
  }
  const next = {};
  for (const [markerId, name] of Object.entries(mappingByName)) {
    const id = byName.get(String(name).trim().toLowerCase());
    if (id) next[markerId] = id;
  }
  mapping = next;
}

let _saveTimer = null;
function saveMappingDebounced() {
  // Debounced: a flurry of manual re-assignments in the UI should not
  // fire a scene.setMetadata round trip per keystroke/click.
  if (_saveTimer) clearTimeout(_saveTimer);
  _saveTimer = setTimeout(async () => {
    try {
      await OBR.room.setMetadata({ [ROOM_MAPPING_KEY]: mappingByName });
    } catch (e) {
      console.error("Failed to persist token pairing:", e);
    }
  }, 300);
}

// ---------------------------------------------------------------------
// Scene item tracking
// ---------------------------------------------------------------------
// Everything that depends on a scene actually being open. Called on
// startup if one already is, and again on every scene change.
//
// OBR.onReady fires when the EXTENSION is ready, which is not the same
// as a scene being ready -- reading scene state there races the scene
// load and quietly comes back empty, which is how the pairing used to be
// read as {} and then saved over the real one. OBR.scene.isReady() and
// onReadyChange are the actual signal.
async function onSceneReady() {
  try {
    const items = await OBR.scene.items.getItems();
    cacheItems(items);
  } catch (e) {
    console.error("Initial scene items fetch failed:", e);
  }
  // After the items are in hand, so the legacy id->name migration has
  // something to resolve ids against.
  await loadMapping();
  try {
    const meta = await OBR.scene.getMetadata();
    if (meta[PROJECTOR_RECT_KEY]) projectorRect = meta[PROJECTOR_RECT_KEY];
  } catch (e) {
    console.error("Could not load the stored projector view:", e);
  }
  resolveMapping();
  renderMappingUI();
  describeProjector();
}

// Cubic Hermite along a leg, with bounded coasting past its end.
//
// p(t) = h00*p0 + h10*m0 + h01*p1 + h11*m1, the standard basis. The
// tangents m0/m1 are displacements per unit t (already multiplied by the
// duration), which is why they can be compared directly with the leg's
// own displacement when clamping.
function evalLeg(seg, now) {
  const raw = (now - seg.startAt) / seg.durMs;
  if (raw <= 0) return { x: seg.fromX, y: seg.fromY };

  if (raw <= 1) {
    const t = raw, t2 = t * t, t3 = t2 * t;
    const h00 = 2 * t3 - 3 * t2 + 1;
    const h10 = t3 - 2 * t2 + t;
    const h01 = -2 * t3 + 3 * t2;
    const h11 = t3 - t2;
    return {
      x: h00 * seg.fromX + h10 * seg.m0x + h01 * seg.toX + h11 * seg.m1x,
      y: h00 * seg.fromY + h10 * seg.m0y + h01 * seg.toY + h11 * seg.m1y,
    };
  }

  // Past the end: hold the target. Do NOT keep extrapolating.
  //
  // This used to coast along the end velocity by up to half a leg, to
  // cover a sample arriving late. The flaw is that the overshoot had
  // no way back. The extrapolation saturated at its cap, so once the
  // mini stopped, the deadband refused further readings (they match the
  // last accepted one), no new leg was ever laid, and the token simply
  // STAYED half a leg past where the mini actually was. Measured
  // against this table's own numbers at ~95ms samples: 6mm of permanent
  // error after a gentle 130mm/s nudge, 16mm after a 335mm/s carry,
  // 48mm -- more than a whole token base -- after a fast slide. That is
  // the "moves further than the mini and stops lining up with it"
  // report, and it got worse the faster you moved, which is why it had
  // no obvious pattern.
  //
  // What it was protecting against is much cheaper than that. Legs are
  // timed from the real decode interval, so one ends just as the next
  // sample is due; a late sample now costs a frame or two of stillness
  // at 62Hz, which is invisible. A permanent positional error is not.
  return { x: seg.toX, y: seg.toY };
}

function cacheItems(items) {
  sceneItemsCache = items;
  // Built once per change rather than scanned per lookup. pushTick needs
  // the item behind each mapped marker on every tick, and a linear find
  // made that cost scale with the SIZE OF THE SCENE -- fine on a bare
  // map, progressively worse on a dungeon full of props, for work that
  // repeats 33 times a second per token.
  itemById = new Map(items.map((i) => [i.id, i]));
  virtualTokens = items.filter(
    (item) => item.layer === "CHARACTER" || item.layer === "MOUNT");
  // Names may have changed, so the derived pairing has to be rebuilt.
  resolveMapping();
}

OBR.onReady(async () => {
  isReady = true;
  setStatus("Loading scene...", "ready");

  watchSyncView();

  OBR.scene.items.onChange((items) => {
    cacheItems(items);
    renderMappingUI();
  });

  // The durable pairing is room state, so another client (or another
  // browser tab) changing it should be picked up here rather than only
  // on reload.
  OBR.room.onMetadataChange((meta) => {
    readProjectorPx(meta);
    const incoming = meta[ROOM_MAPPING_KEY];
    if (incoming && typeof incoming === "object") {
      mappingByName = { ...incoming };
      resolveMapping();
      renderMappingUI();
    }
  });

  // Re-run the scene-dependent setup on every scene change: this is what
  // makes a newly opened scene pair itself up by name.
  OBR.scene.onReadyChange((ready) => {
    if (ready) onSceneReady().catch((e) => console.error(e));
  });
  try {
    if (await OBR.scene.isReady()) await onSceneReady();
  } catch (e) {
    console.error("Could not determine scene readiness:", e);
  }

  // There is deliberately NO pruner here any more.
  //
  // The previous version deleted any pairing whose item id was absent
  // from the current scene and persisted that deletion, reasoning that
  // the GM must have deleted the token. But "absent from the current
  // scene" is also true while a scene is still loading, and true for
  // every entry the moment a DIFFERENT scene opens -- so the pairing was
  // routinely wiped by ordinary use, which is both the lost-mapping
  // report and the reason syncing stopped while the camera still saw
  // everything.
  //
  // Nothing needs pruning now: mapping is derived by resolveMapping()
  // from names each time the scene changes, so a token that really has
  // been deleted simply stops resolving, and one that comes back -- or
  // appears in the next scene under the same name -- starts resolving
  // again on its own.

  wireUi();
  // Restore BOTH saved fields. trackerAuth was being written to
  // localStorage and never read back into its input, so the box looked
  // empty every session even though polling was authenticating fine --
  // which invites retyping it, and a typo there breaks the connection.
  if (trackerUrl) document.getElementById("trackerUrl").value = trackerUrl;
  if (trackerAuth) document.getElementById("trackerAuth").value = trackerAuth;
  if (trackerUrl) startPolling();
  setStatus(trackerUrl ? "Connecting..." : "Enter tracker URL to connect", "ready");
});

// ---------------------------------------------------------------------
// Polling the tracker
// ---------------------------------------------------------------------
// Follows the tracker frame by frame instead of on a timer.
//
// The old fixed 150ms interval could not be right at any value, because
// the tracker's own frame period is both unknown here and variable
// (~94ms at the 10.6fps the server currently manages). Poll faster than
// it produces and most requests return a frame already seen; poll slower
// and every reading is stale; poll anywhere near it and the two beat
// together, so the age of the data swings between nothing and a whole
// interval -- which is exactly the irregular, lurching movement this is
// fixing. /api/tokens?since=&wait= blocks server-side until there is
// genuinely something new, so this loop runs at the frame rate without
// knowing what the frame rate is.
// Generation token rather than a running/stop flag pair.
//
// With a boolean pair, whether a restart leaves a loop running depends on
// where the old loop happened to be when stop was called: if it was
// mid-fetch it keeps going, and if it had just exited it cleared the
// "running" flag after the new start had already declined to begin.
// There is an ordering in which both loops end up stopped and syncing
// dies silently with the camera still connected -- which is one of the
// candidates for the reported stall. A generation counter has no such
// ordering: exactly the newest loop runs, and every older one exits the
// next time it looks.
let streamGen = 0;

async function streamLoop(myGen) {
  let seq = -1;
  let backoffMs = 0;
  while (myGen === streamGen) {
    try {
      const data = await apiFetch(
        `/api/tokens?since=${seq}&wait=${STREAM_WAIT_S}`);
      if (typeof data.frame_seq === "number") {
        // Only treat it as a sample if the frame actually advanced; a
        // long-poll that times out on an idle camera returns the same
        // frame, and feeding that to the interpolator would read as the
        // token having stopped and restarted.
        if (data.frame_seq !== seq) {
          seq = data.frame_seq;
          onSample(data);
        }
      } else {
        // Server predates ?since= support: fall back to the old
        // behaviour rather than spinning as fast as the network allows.
        onSample(data);
        await new Promise((r) => setTimeout(r, POLL_INTERVAL_MS));
      }
      backoffMs = 0;
    } catch (e) {
      setStatus(`Tracker error: ${e.message}`, "error");
      // Back off on failure so a stopped server is not hammered, but
      // recover quickly once it answers again.
      backoffMs = Math.min(backoffMs ? backoffMs * 2 : 250, 5000);
      await new Promise((r) => setTimeout(r, backoffMs));
    }
  }
}

function startPolling() {
  stopPolling();
  streamLoop(++streamGen);
}

function stopPolling() {
  closeAllInteractions();
  // Invalidates every in-flight loop; the next one to come back from its
  // await sees a changed generation and returns.
  streamGen++;
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = null;
  if (pushTimer) clearInterval(pushTimer);
  pushTimer = null;
  sampleIntervalMs = 0;
  lastSampleAt = 0;
  segment = {};
  motionState = {};
  lastReportedAt = {};
  lastMeasuredAt = {};
  renderVel = {};
  lastRenderAt = {};
}

// One frame's worth of tracker data. Errors are handled by streamLoop,
// which owns the retry/backoff policy -- this only has to deal with a
// sample that did arrive.
async function onSample(data) {
  noteSampleArrived();
  latestPhysicalTokens = data.tokens || [];
  playAreaMm = data.play_area_mm;
  // Report the rate SAMPLES actually arrive at, next to the rate the
  // tracker claims. If those two disagree, the problem is the link or
  // this loop, not the camera -- and that was not previously
  // distinguishable from the panel.
  const arrHz = sampleIntervalMs ? (1000 / sampleIntervalMs) : 0;
  // Server-side age of the reading we just received, in ms: how long
  // after the camera measured a position the browser learned about it.
  //
  // Measured against the server's own clock on both ends (its frame
  // timestamp minus the token's measured_at), so it needs no clock sync
  // and includes the processing the server did. It does NOT include
  // camera exposure, RTSP buffering, this network hop, or Owlbear's own
  // propagation to the projector -- none of which the browser can see,
  // so none of which this claims to measure.
  if (typeof data.last_frame_time === "number" && latestPhysicalTokens.length) {
    const freshest = Math.max(
      ...latestPhysicalTokens.map((t) => t.measured_at || 0));
    if (freshest > 0) {
      const ageMs = (data.last_frame_time - freshest) * 1000;
      if (ageMs >= 0 && ageMs < 5000) {
        serverAgeMs = serverAgeMs ? 0.8 * serverAgeMs + 0.2 * ageMs : ageMs;
      }
    }
  }
  setStatus(
    data.connected
      ? `Tracking (${latestPhysicalTokens.length} tokens, `
        + `${data.fps.toFixed(0)}fps camera`
        + (arrHz ? `, ${arrHz.toFixed(0)}/s here` : "")
        + lagLabel() + motionLabel() + ")"
      : "Camera disconnected",
    data.connected ? "ready" : "warn");
  autoMatchByName();
  await pushPositions();
  renderMappingUI();
}

// Convenience auto-matching: if a physical token's assigned name (set in
// the web dashboard) matches an unmapped scene item's name, map it
// automatically. This never overrides an EXISTING mapping (manual or
// previously auto-matched), only fills gaps -- same non-destructive
// behaviour v1 had, just now actually persisted afterward.
// Pairs a marker to a scene token whose name matches the name the
// TRACKER has for that marker.
//
// This is what makes a new scene work with no setup: name the marker
// once in the tracker dashboard (it is stored there, not in any scene),
// give the token the same name, and every scene from then on pairs
// itself. Opening a fresh scene with a token called "Aragorn" picks up
// marker 4 again without the GM touching the panel.
//
// It never overrides a pairing already recorded -- manual choices and
// earlier matches win, so this only ever fills gaps.
// Repairs pairings broken by the rename this extension used to do.
//
// An earlier build copied the tracker's name onto the paired token. Where
// the token had a different name, that left the pairing pointing at a
// name nothing has any more -- and because a pairing existed,
// autoMatchByName would not step in. The token stayed unmapped until the
// GM re-picked it by hand.
//
// Recoverable without asking, because the old rename always set the item
// to the MARKER's own name: so a pairing that resolves to nothing, whose
// marker name does match a token no other marker has claimed, is almost
// certainly this damage, and re-pointing it is what the GM would do
// anyway. Deliberately narrow -- it only touches pairings that currently
// resolve to NOTHING, so a deliberate choice whose token is merely
// absent from this scene is left alone to start working again when that
// scene comes back.
function repairRenamedPairings() {
  let changed = false;
  const claimed = new Set(Object.values(mapping));
  const byName = new Map();
  for (const vt of virtualTokens) {
    const n = itemName(vt).trim().toLowerCase();
    if (n && !byName.has(n)) byName.set(n, vt);
  }
  for (const pt of latestPhysicalTokens) {
    const key = String(pt.marker_id);
    const stored = mappingByName[key];
    if (!stored || mapping[key] || !pt.name) continue;   // absent or fine
    const cand = byName.get(String(pt.name).trim().toLowerCase());
    if (!cand || claimed.has(cand.id)) continue;
    if (String(stored).trim().toLowerCase()
        === String(pt.name).trim().toLowerCase()) continue;   // already right
    console.info(`Re-pointing marker ${key} from "${stored}" to `
                 + `"${itemName(cand)}" -- an older build had renamed the `
                 + `token out from under the pairing.`);
    mappingByName[key] = itemName(cand);
    claimed.add(cand.id);
    changed = true;
  }
  if (changed) {
    resolveMapping();
    saveMappingDebounced();
  }
}

function autoMatchByName() {
  repairRenamedPairings();
  let changed = false;
  const haveName = new Set(
    Object.values(mappingByName).map((n) => String(n).trim().toLowerCase()));
  for (const pt of latestPhysicalTokens) {
    const key = String(pt.marker_id);
    if (mappingByName[key] || !pt.name) continue;
    const want = String(pt.name).trim().toLowerCase();
    // Do not hand two markers the same token.
    if (haveName.has(want)) continue;
    const match = virtualTokens.find(
      (vt) => itemName(vt).trim().toLowerCase() === want);
    if (match) {
      mappingByName[key] = itemName(match);
      haveName.add(want);
      changed = true;
    }
  }
  if (changed) {
    resolveMapping();
    saveMappingDebounced();
  }
}

// ---------------------------------------------------------------------
// Position sync
// ---------------------------------------------------------------------
// Smoothing happens in MILLIMETRE space, not scene space, and that is
// what makes a physical drag and a map re-anchor behave differently
// without either being special-cased:
//
//   a mini is moved      -> its millimetres change -> eased, so the
//                           token glides to the new spot
//   the map is re-synced -> the mm->scene CONVERSION changes while the
//                           millimetres do not -> every token jumps at
//                           once, which is what should happen; the map
//                           moved, not the minis
//
// Easing in scene space would smear that jump into a slow slide of every
// token across the map, which is exactly the "tokens walking" being
// avoided elsewhere.
let targetMm = {};        // marker_id -> {x, y, name} most recent READ
let smoothMm = {};        // marker_id -> {x, y} what is on the map now
// marker_id -> the straight line currently being traversed:
// {fromX, fromY, toX, toY, startAt, durMs}. One segment per sample, so
// the token travels at a constant speed and arrives exactly as the next
// sample is due. See pushTick for why that beats easing toward a target.
let segment = {};
let anchorCtx = null;     // mm -> scene conversion, refreshed per poll
let pushTimer = null;

// --- sample timing, for interpolation --------------------------------
// Measured arrival period of tracker frames, smoothed. Interpolation
// needs to know how long a segment between two samples should take, and
// it cannot be assumed: the tracker's frame rate varies with load (it
// has run anywhere from 4 to 20fps across this project's life).
let sampleIntervalMs = 0;
let lastSampleAt = 0;
// Smoothed server-side age of incoming readings; see onSample.
let serverAgeMs = 0;
// marker id -> { moving: bool, still: int } for the deadband hysteresis.
let motionState = {};
// marker id -> when the tracker last reported it at all, for pruning.
let lastReportedAt = {};
// marker id -> the measured_at of the last ACCEPTED reading, in the
// server's clock. Differencing two of these gives the time the real mini
// actually took to cover the distance between them, which is what the
// animation is timed from.
let lastMeasuredAt = {};
// marker id -> {x, y} rendered velocity in mm per ms, by finite
// difference. Carried into the next leg as its starting tangent so
// motion is continuous across sample boundaries instead of restarting
// from rest every leg.
let renderVel = {};
let lastRenderAt = {};
// How long a marker must go unreported before its interpolation state is
// forgotten. Comfortably longer than the occasional dropped frame.
// How long a marker must be unseen before its motion state is thrown
// away. Once it is, the next sighting has nowhere to animate FROM and
// has to snap -- so this is also the longest a mini can be off the
// table and still glide back to wherever it is put down.
//
// 3s was too short, because it was set against "a marker blinking out
// for one frame" without considering the other end. A mini spends 1-2s
// in the air on an ordinary move (measured), and much longer than that
// whenever its owner picks it up, looks at the map and decides -- which
// is most of what happens at a real table. Every one of those came back
// as a teleport. Nothing is spent on remembering for longer: pushTick
// stops writing a token as soon as its leg finishes.
const STALE_MARKER_MS = 15000;

function noteSampleArrived() {
  const now = performance.now();
  if (lastSampleAt) {
    const dt = now - lastSampleAt;
    // Ignore absurd gaps (tab backgrounded, server restarted) rather
    // than letting one of them poison the estimate for the next minute.
    if (dt > 10 && dt < 2000) {
      sampleIntervalMs = sampleIntervalMs
        ? 0.8 * sampleIntervalMs + 0.2 * dt
        : dt;
    }
  }
  lastSampleAt = now;
}

// Refreshed once per poll rather than per token: these are properties of
// the scene or the client. The grid used to be queried inside the token
// loop -- six tokens at a 150ms poll meant ~80 SDK round trips a second
// to re-read two numbers that had not changed.
async function refreshAnchorContext() {
  if (!playAreaMm) { anchorCtx = null; return; }
  const [widthMm, heightMm] = playAreaMm;
  try {
    if (positionAnchor === "projector") {
      // While sync view is on the projector IS this view, so read it
      // live; otherwise use the rect frozen when sync stopped.
      const rect = await resolveProjectorRect();
      if (!rect) { anchorCtx = null; return; }
      if (syncViewActive && !reportedProjectorRect) {
        // Keep the stored rect current the whole time sync is live, so
        // that turning sync off leaves a usable calibration behind
        // whether or not the off-transition event is seen. Writing it to
        // scene metadata is left to that transition -- persisting at poll
        // rate would be a scene write several times a second.
        projectorRect = rect;
      }
      anchorCtx = { mode: "projector", widthMm, heightMm, rect };
    } else if (positionAnchor === "viewport") {
      const [w, h] = await Promise.all([
        OBR.viewport.getWidth(),
        OBR.viewport.getHeight(),
      ]);
      if (!(w > 0) || !(h > 0)) { anchorCtx = null; return; }
      anchorCtx = { mode: "viewport", widthMm, heightMm, w, h };
    } else {
      // Only scene anchoring needs the grid, so a scene with no grid
      // configured still syncs in the other two modes.
      const [dpi, scale] = await Promise.all([
        OBR.scene.grid.getDpi(),
        OBR.scene.grid.getScale(),
      ]);
      const mmPerCell = scale.parsed.multiplier * mmPerUnit(scale.parsed.unit);
      if (!(dpi > 0) || !(mmPerCell > 0)) { anchorCtx = null; return; }
      anchorCtx = { mode: "scene", widthMm, heightMm, pxPerMm: dpi / mmPerCell };
    }
  } catch (e) {
    anchorCtx = null;   // not ready yet; try again next poll
  }
}

async function mmToScene(xMm, yMm, ctx) {
  if (ctx.mode === "projector") {
    // The projector maps its whole visible scene rect onto the play
    // area, so a token's millimetres are just a fraction of that rect.
    // No screen pixels in this path at all, which is what makes it
    // independent of the projector window's pixel size.
    return {
      x: ctx.rect.x + (xMm / ctx.widthMm) * ctx.rect.w,
      y: ctx.rect.y + (yMm / ctx.heightMm) * ctx.rect.h,
    };
  }
  if (ctx.mode === "viewport") {
    return OBR.viewport.inverseTransformPoint({
      x: (xMm / ctx.widthMm) * ctx.w,
      y: (yMm / ctx.heightMm) * ctx.h,
    });
  }
  return { x: xMm * ctx.pxPerMm, y: yMm * ctx.pxPerMm };
}

// Does this reading count as movement?
//
// The deadband exists to stop a token twitching on measurement noise
// while it sits untouched. Applied as one flat threshold, though, it
// also throttles genuine SLOW movement: a mini nudged a millimetre at a
// time is held until the accumulated distance finally clears the gate
// and then jumps the whole way at once -- the opposite of smooth, and
// a real part of the remaining jerkiness.
//
// So the threshold is hysteretic. At rest it is the full deadband, which
// is what suppresses jitter. Once a token is established as moving it
// drops to a quarter of that, so slow drags flow through, and it only
// re-arms after several consecutive near-stationary samples. A Schmitt
// trigger, in other words: a different threshold for starting to move
// than for being considered stopped.
function acceptReading(key, pt, prev) {
  if (!prev) return true;                    // first sight: always take it
  if (!(deadbandMm > 0)) return true;        // feature off
  const st = motionState[key] || (motionState[key] = { moving: false, still: 0 });
  const d = Math.hypot(pt.x_mm - prev.x, pt.y_mm - prev.y);
  const gate = st.moving ? deadbandMm * MOVING_DEADBAND_FRAC : deadbandMm;

  if (d >= gate) {
    st.moving = true;
    // Only genuinely small steps count toward settling, so a slow drag
    // does not accidentally decay into "at rest" mid-movement.
    st.still = d < deadbandMm ? st.still + 1 : 0;
    if (st.still >= STILL_SAMPLES_TO_REST) {
      st.moving = false;
      st.still = 0;
    }
    return true;
  }

  // Under the gate: not movement.
  st.still = Math.min(st.still + 1, STILL_SAMPLES_TO_REST);
  if (st.still >= STILL_SAMPLES_TO_REST) {
    st.moving = false;
    st.still = 0;
  }
  return false;
}

// Called from the poll: records WHERE each token is, and does not touch
// the scene. Separating "what the camera says" from "what gets drawn"
// is what lets the two run at different rates -- the tracker reports at
// its own pace, the easing runs at PUSH_INTERVAL_MS.
function updateTargets() {
  // Forget markers the tracker has stopped reporting at all.
  //
  // Without this, every per-marker map (targetMm, smoothMm, segment,
  // motionState) kept an entry for a marker taken off the table for the
  // rest of the session, and pushTick went on interpolating and looking
  // it up every tick for a token nothing was driving. Bounded by the
  // codebook size so it was never going to exhaust anything, but it is
  // wasted work in the hot path and it makes the panel's own state a
  // misleading picture of what is actually being tracked.
  //
  // Done against the raw report rather than the accepted targets, so a
  // marker merely sitting in the deadband is NOT forgotten -- it is
  // still being seen, just not moving.
  //
  // And only after a sustained absence, not a single missing frame. A
  // marker blinking out for one frame is routine; dropping its state
  // then would throw away the leg it was mid-way through and make it
  // SNAP on return instead of gliding, which is the opposite of what
  // the rest of this file is for. STALE_MARKER_MS is long enough that
  // only a marker genuinely off the table is forgotten.
  const nowMs = performance.now();
  for (const pt of latestPhysicalTokens) lastReportedAt[String(pt.marker_id)] = nowMs;
  for (const key of Object.keys(targetMm)) {
    const seen = lastReportedAt[key];
    if (seen !== undefined && (nowMs - seen) < STALE_MARKER_MS) continue;
    delete targetMm[key];
    delete smoothMm[key];
    delete segment[key];
    delete motionState[key];
    delete lastReportedAt[key];
    delete lastMeasuredAt[key];
    delete renderVel[key];
    delete lastRenderAt[key];
    delete idleTicks[key];
    // sentScene is deliberately NOT dropped here. A marker that was
    // being animated is in the batched interaction, which holds its
    // position as a local override; losing it from the membership set
    // next tick triggers a rebuild, and that rebuild COMMITS from
    // sentScene. Clearing it first would drop the override without
    // committing, so the token would snap back to wherever the last
    // commit happened to leave it. It is one point per marker, bounded
    // by the codebook, and it is overwritten if the marker returns.
  }

  for (const pt of latestPhysicalTokens) {
    // Only act on a position that was actually READ this frame.
    //
    // The tracker also publishes HELD positions -- the last confirmed
    // place of a token whose code it cannot currently read (a hand over
    // it, a mini covering part of the ring). Those are correct as "where
    // it was", but they are not news, and pushing them would let a stale
    // or slightly-off position overwrite a good one. Skipping them
    // leaves whatever is on the map untouched, which is right for a
    // token that is merely unreadable: it has not moved as far as
    // anyone knows.
    if (pt.coasting) continue;
    const key = String(pt.marker_id);
    const prev = targetMm[key];
    if (!acceptReading(key, pt, prev)) {
      // Held by the deadband. Still let a rename through -- suppressing
      // jitter should not suppress a new name.
      if (prev) prev.name = pt.name;
      continue;
    }
    targetMm[key] = { x: pt.x_mm, y: pt.y_mm, name: pt.name };

    // Start a new leg from wherever the token is being drawn right now,
    // not from the previous target: if the last leg was cut short (a
    // late sample, a backgrounded tab) the drawn position is what the
    // operator can actually see, and interpolating from anywhere else
    // would make the token jump before it moves.
    const at = smoothMm[key];

    // Time since the reading this one is measured against, on the
    // tracker's own frame clock. Needed BEFORE the snap decision now,
    // because that decision is about speed rather than distance.
    const prevMeas = lastMeasuredAt[key];
    const gapMs =
      (typeof pt.measured_at === "number" && typeof prevMeas === "number")
        ? (pt.measured_at - prevMeas) * 1000
        : 0;

    // Teleport only what no hand could have produced.
    //
    // This used to be a flat distance: any step over SNAP_MM snapped,
    // on the reasoning that such a step must be a lift-and-place or a
    // re-acquisition rather than movement. The first half of that is
    // true and the conclusion drawn from it was wrong. A lift-and-place
    // IS the commonest thing anyone does with a miniature, and it is
    // real movement -- measured, those come back as 170-330mm steps at
    // 128-335mm/s with the marker absent for 1-1.8s while it is in the
    // air. Snapping them is why a token still appeared to teleport no
    // matter how smooth the curve was: the curve was never reached.
    //
    // A mini that was carried somewhere should glide there, so this is
    // OFF by default (snapSpeedMmPerS 0) and an operator who wants the
    // old behaviour back sets a speed. The cases are not marginal if
    // they do: measured, carrying a mini runs 128-335mm/s and the
    // fastest slide caught was 1019mm/s, while the one artifact in the
    // capture was 3826mm/s. Below SNAP_MM nothing snaps at any setting,
    // so ordinary motion never consults the clock.
    //
    // gapMs of 0 means the timing is unknown (a first reading, or a
    // tracker not reporting measured_at), which makes the speed
    // unknowable; a large step then snaps, as it did before.
    const dist = at ? Math.hypot(pt.x_mm - at.x, pt.y_mm - at.y) : 0;
    const speed = gapMs > 0 ? (dist / gapMs) * 1000 : Infinity;
    const impossible = snapSpeedMmPerS > 0
      && dist > SNAP_MM && speed > snapSpeedMmPerS;
    if (!at || impossible) {
      segment[key] = null;        // snap; pushTick handles the teleport
      lastMeasuredAt[key] = pt.measured_at;
      renderVel[key] = { x: 0, y: 0 };
    } else {
      // Duration from the DECODE timestamps, not from arrival times.
      //
      // The real mini covered this distance in exactly the interval
      // between the two measurements, so replaying it over that same
      // interval reproduces the speed it was actually moved at -- which
      // is the point. Arrival-time intervals would instead fold in
      // camera cadence, server load and network jitter, none of which
      // the hand knows about.
      let durMs = (sampleIntervalMs || DEFAULT_SAMPLE_MS) * LEG_HEADROOM;
      if (gapMs >= MIN_LEG_MS) durMs = Math.min(gapMs, MAX_LEG_MS);
      // Stretch the leg only for a step the camera did NOT watch happen.
      //
      // The floor exists because a mini lifted over a wall and set down
      // reappears in the next frame, so the measured interval would
      // replay the whole move in ~95ms. It must not apply to ordinary
      // dragging, which is exactly what it was doing: a drag faster than
      // MAX_RENDER_MM_PER_S had every leg stretched, so the token could
      // never render faster than 600mm/s however fast the mini went. It
      // fell behind at the difference -- 419mm after one second of a
      // 1019mm/s slide, the fastest speed actually measured here -- and
      // then kept travelling for 0.7s after the mini stopped. Lag during
      // the move, overshoot at the end, both speed-dependent.
      //
      // SNAP_MM already marks the boundary between the two cases, and it
      // is not a close call: at ~10fps it is 1579mm/s, well above any
      // hand, while the fastest real slide measured was 1019mm/s. So
      // continuous tracking always replays at the interval it was
      // measured over -- the hand's true speed -- and only a step big
      // enough to be a carry is slowed down to be visible.
      if (dist > SNAP_MM) {
        const slowest = (dist / MAX_RENDER_MM_PER_S) * 1000;
        if (slowest > durMs) durMs = Math.min(slowest, MAX_LEG_MS);
      }
      lastMeasuredAt[key] = pt.measured_at;

      const dx = pt.x_mm - at.x, dy = pt.y_mm - at.y;
      // End tangent = this leg's own average displacement. With the
      // start tangent inherited below, a steady drag has both equal and
      // the cubic collapses to a straight line at constant speed -- so
      // a continuous drag does NOT pulse fast/slow at every sample
      // boundary, which is what per-leg ease-in-and-out would do.
      let m1x = dx, m1y = dy;
      // Start tangent = the velocity actually on screen right now, so
      // there is no discontinuity at the join. Zero when starting from
      // rest, which is what produces the ease-IN; inherited mid-drag,
      // which is what keeps it smooth; and it is what lets the leg
      // after a stop ease OUT, since that leg has a small displacement
      // and a non-zero entry speed.
      const v = renderVel[key] || { x: 0, y: 0 };
      let m0x = v.x * durMs, m0y = v.y * durMs;
      // Monotonicity clamp: a tangent far longer than the displacement
      // overshoots and comes back.
      const dLen = Math.hypot(dx, dy);
      const mLen = Math.hypot(m0x, m0y);
      const maxLen = TANGENT_CLAMP * dLen;
      if (mLen > maxLen && mLen > 1e-9) {
        const k = maxLen / mLen;
        m0x *= k; m0y *= k;
      }
      segment[key] = {
        fromX: at.x, fromY: at.y,
        toX: pt.x_mm, toY: pt.y_mm,
        m0x, m0y, m1x, m1y,
        startAt: performance.now(),
        durMs,
      };
    }
  }
}

// Guards the live rect refresh below. While the map is being panned the
// parent frame is busy, so a round trip can take longer than the tick
// interval; without this, ticks would queue refreshes faster than they
// complete and fall further and further behind.
let _rectRefreshInFlight = false;
let _lastRectRefreshAt = 0;

// Live interactions, keyed by marker.
//
// OBR.interaction is Owlbear's own channel for continuous movement:
// "high frequency updates are applied in real-time locally but sampled
// at a lower frequency to be sent over the network to other players. On
// the receiving end low frequency snapshots are buffered and
// interpolated to ensure smooth playback." That last part is the reason
// to use it -- the PROJECTOR is a receiving client, so Owlbear does the
// smoothing there instead of it depending on how often we can get a
// scene write through. Dispatching is also a fire-and-forget patch
// rather than updateItems' awaited round trip.
//
// It is only used for motion. A jump still goes through
// scene.items.updateItems, because an interaction is a transient local
// override: the scene itself is not changed until something commits it,
// and a teleport wants to be a real, persisted, single-step move.
//
// `position` is on Owlbear's documented list of values an interaction
// may change. Note the docs also say the fast path "works by skipping
// the processing of any hierarchy data", so attachments are not
// guaranteed to follow a token mid-interaction; they catch up when the
// interaction is committed. That is why idle commits are not deferred
// indefinitely.
// ONE interaction covering every token currently being animated.
//
// OBR.interaction is Owlbear's own channel for continuous movement:
// "high frequency updates are applied in real-time locally but sampled
// at a lower frequency to be sent over the network to other players. On
// the receiving end low frequency snapshots are buffered and
// interpolated to ensure smooth playback."
//
// startItemInteraction takes `Item | Item[]`, and the array form is the
// reason this is one interaction and not one per token. Separate
// interactions are separate sample streams, so the projector -- a
// receiving client -- can be handed their snapshots at different
// moments and show two minis that moved together arriving one after the
// other. Batched, there is a single stream and a single snapshot, so
// they land in the same frame on every client.
//
// Only motion goes through it. A jump still goes through
// scene.items.updateItems, because an interaction is a transient local
// override: the scene is not changed until something commits it, and a
// teleport wants to be a real, persisted, single-step move.
//
// `position` is on Owlbear's documented list of interactive values. The
// docs also say the fast path "works by skipping the processing of any
// hierarchy data", so attachments are not guaranteed to follow a token
// mid-interaction; they catch up on commit, which is why an idle token
// is committed rather than held indefinitely.
let batch = null;              // { update, stop, startedAt, ids, index }
let batchPending = false;      // startItemInteraction in flight
let batchFailedAt = undefined; // when the last attempt failed
const sentScene = {};          // key -> last scene position pushed, either path
const idleTicks = {};          // key -> consecutive ticks with no movement

// Membership is the sorted item ids, so a change of WHICH tokens are
// moving is a single cheap comparison.
const batchKey = (ids) => ids.join("|");

function openBatch(items, now) {
  if (batch || batchPending) return;
  if (batchFailedAt !== undefined && (now - batchFailedAt) < INTERACTION_RETRY_MS) {
    return;
  }
  batchPending = true;
  // Sorted, because the membership key is compared against a sorted
  // list every tick. Keyed on the natural map order instead, the two
  // would disagree whenever that order was not already sorted, and the
  // batch would be torn down and rebuilt on EVERY tick. Sorting the
  // items (not just the ids) also keeps `index` aligned with the draft
  // array the dispatch writes into.
  const ordered = [...items].sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  const ids = ordered.map((i) => i.id);
  OBR.interaction.startItemInteraction(ordered)
    .then(([update, stop]) => {
      batch = {
        update, stop, startedAt: performance.now(), ids,
        key: batchKey(ids),
        // Where each item sits in the draft array, so a dispatch does
        // not have to search it per token per tick.
        index: new Map(ids.map((id, i) => [id, i])),
      };
      batchFailedAt = undefined;
    })
    .catch(() => { batchFailedAt = performance.now(); })
    .finally(() => { batchPending = false; });
}

// Commit where the tokens actually are, THEN release them.
//
// Order matters. An interaction only overrides position locally, so
// stopping first would snap every token back to whatever the scene
// still says until the write lands a few milliseconds later -- a twitch
// at the end of every move. Writing first means the scene already
// agrees before the override is dropped.
async function closeBatch(commits) {
  const live = batch;
  if (!live) return;
  batch = null;
  // Hold the same guard opening respects, so the re-arm path cannot
  // clear `batch` here and let the next tick open a replacement while
  // this one is still awaiting its commit and has not been stopped.
  batchPending = true;
  try {
    const ids = Object.keys(commits || {});
    if (ids.length) {
      await OBR.scene.items.updateItems(ids, (items) => {
        for (const item of items) {
          const p = commits[item.id];
          if (p) item.position = p;
        }
      });
    }
  } catch (e) {
    // Nothing useful to do, and the stop below still has to happen or
    // the tokens stay stuck under a dead override.
  }
  try { live.stop(); } catch (e) { /* already gone */ }
  batchPending = false;
}

// Everything the batch is holding, as an id -> position map, so a close
// can commit the last rendered position of each.
function batchCommits() {
  if (!batch) return {};
  const out = {};
  for (const [key, itemId] of Object.entries(mapping)) {
    if (batch.index.has(itemId) && sentScene[key]) out[itemId] = sentScene[key];
  }
  return out;
}

function closeAllInteractions() {
  closeBatch(batchCommits()).catch(() => {});
  for (const k of Object.keys(idleTicks)) delete idleTicks[k];
}

// Animation-loop health, measured rather than assumed.
//
// Every property the easing relies on is stated in terms of the tick
// rate -- "three or four steps across a ~100ms sample segment" -- and
// nothing checked that the loop actually ACHIEVES that rate. It cannot
// be taken for granted: each tick ends in an updateItems, which is a
// postMessage into the parent frame plus a broadcast to every connected
// client, and a browser throttles setInterval hard in a background tab.
// If the loop is really running at 5Hz there is at most one step per
// leg, which looks exactly like the token jumping straight to each new
// reading however correct the curve is.
let _pushInFlight = false;
let _lastPushAt = 0;
let pushRateHz = 0;        // ticks that actually RAN, per second
let pushWriteMs = 0;       // what updateItems costs, per tick

async function pushTick() {
  if (travelling) return;          // see Travel Mode
  if (!anchorCtx) return;

  // Read once, at the top: both the rect-refresh throttle below and the
  // interpolation further down need it, and taking the clock twice in
  // one tick would let them disagree about when "now" is.
  const now = performance.now();

  // Achieved rate, not the configured one: ticks skipped because the
  // previous one was still in flight are excluded, so this is the real
  // number of animation frames the token gets per second.
  if (_lastPushAt) {
    const dt = now - _lastPushAt;
    if (dt > 0 && dt < 2000) {
      const hz = 1000 / dt;
      pushRateHz = pushRateHz ? 0.9 * pushRateHz + 0.1 * hz : hz;
    }
  }
  _lastPushAt = now;

  // While sync view is on, the projector IS this view, so the rect has to
  // keep up with the pan rather than with the tracker poll. Refreshing it
  // only once per 150ms poll made following a moving map visibly choppy.
  // This runs at tick rate instead, and is the only SDK read in the hot
  // path.
  if (anchorCtx.mode === "projector" && reportedProjectorRect) {
    // A projector client is reporting, so there is nothing to re-derive:
    // its advertisement arrives on party changes and is already current.
    anchorCtx.rect = reportedProjectorRect;
  } else if (anchorCtx.mode === "projector" && projectorViewportPx
             && !syncViewActive) {
    // Frozen view, known projector size: re-centre the stored rect on
    // the projector's extent rather than this window's.
    const d = projectorRectFromStoredPx(projectorRect);
    if (d) anchorCtx.rect = d;
  } else if (anchorCtx.mode === "projector" && syncViewActive
      && !_rectRefreshInFlight
      && (now - _lastRectRefreshAt) >= RECT_REFRESH_MS) {
    _rectRefreshInFlight = true;
    _lastRectRefreshAt = now;
    visibleSceneRect()
      .then((r) => {
        if (!r) return;
        projectorRect = r;
        // Convert to the projector's extent if its size is known.
        anchorCtx.rect = projectorRectFromStoredPx(r) || r;
      })
      .catch(() => {})
      .finally(() => { _rectRefreshInFlight = false; });
  }

  // Interpolation reads the clock directly (see `now` above) rather than
  // accumulating per-tick deltas, so a missed or late tick cannot drift
  // the position away from where the elapsed time says it should be.

  // Motion is a straight line at constant speed between consecutive
  // samples (see updateTargets, which lays each leg down), not an ease
  // toward the newest target.
  //
  // Exponential easing was the wrong tool and it is worth being precise
  // about why, because it looked reasonable. The rate was 20/s, a 50ms
  // time constant, so one tick covered 63% of the remaining gap and
  // three covered 95% -- while samples arrived every ~100ms or worse.
  // The token lunged most of the way immediately, crawled through the
  // asymptote, then sat still waiting for the next sample: lurch,
  // settle, pause, repeat. That is the jerkiness, and no choice of rate
  // fixes it, because a decay constant knows nothing about when the
  // next instruction is due. Too fast and it stops early; too slow and
  // it never catches up.
  //
  // Interpolating along a timed leg instead means the token is moving
  // whenever the mini is moving, at the speed the mini is actually
  // going, arriving just as the next sample lands. The lag is then one
  // sample period and nothing else -- predictable rather than a tail
  // that asymptotes.

  const updates = [];      // scene writes: jumps, and the opening tick
  const animating = [];    // tokens the batched interaction should carry
  let wantRebuild = false; // membership changed, or the batch must retire
  for (const [key, tgt] of Object.entries(targetMm)) {
    const itemId = mapping[key];
    if (!itemId) continue;
    const targetItem = itemById.get(itemId);
    if (!targetItem) continue;

    let cur = smoothMm[key];
    const seg = segment[key];
    if (!cur || !seg) {
      // First sight of this token, or a step too large to be a hand
      // moving it -- a lift-and-place, or a re-acquisition after the
      // code was unreadable for a while. Interpolating across that
      // would slide the token over everything in between; go straight
      // there. (updateTargets clears the segment to request this.)
      cur = { x: tgt.x, y: tgt.y };
    } else {
      cur = evalLeg(seg, now);
    }
    // Rendered velocity by finite difference, in mm/ms. This is what the
    // next leg inherits as its starting tangent, and it is taken from
    // what is actually on screen rather than from the data, so the join
    // is continuous even when a sample was late or a leg was cut short.
    const prevAt = lastRenderAt[key];
    const prevPos = smoothMm[key];
    if (prevPos && prevAt !== undefined && now > prevAt) {
      const dt = now - prevAt;
      const vx = (cur.x - prevPos.x) / dt;
      const vy = (cur.y - prevPos.y) / dt;
      const pv = renderVel[key] || { x: 0, y: 0 };
      // Lightly smoothed: a single 30ms tick is a noisy velocity
      // estimate, and the tangent it feeds should not jitter.
      renderVel[key] = { x: 0.5 * pv.x + 0.5 * vx, y: 0.5 * pv.y + 0.5 * vy };
    }
    lastRenderAt[key] = now;
    smoothMm[key] = cur;

    const scenePoint = await mmToScene(cur.x, cur.y, anchorCtx);
    // What "has it moved" is measured against.
    //
    // Normally the item in the scene, which is authoritative and
    // self-correcting: if a write is ever lost, the next tick still sees
    // the old position and tries again.
    //
    // That breaks down only while an interaction is open, because then
    // the scene deliberately still holds the pre-interaction position --
    // so every tick would measure a large distance, no token would ever
    // look idle, and the interaction would never commit. For that case
    // only, compare against the last position we dispatched.
    const ref = (batch && batch.index.has(itemId))
      ? (sentScene[key] || targetItem.position)
      : targetItem.position;
    const dist = Math.hypot(ref.x - scenePoint.x, ref.y - scenePoint.y);
    // POSITION ONLY. This must never write item.name.
    //
    // It used to copy the tracker's name onto the token, from back when
    // pairing was keyed by item id and the rename was a harmless
    // convenience. Once pairing became keyed by NAME that same rename
    // destroyed the thing it was keyed on: pair marker 4 ("Aragorn") to
    // a token called "Gandalf", the pairing records "Gandalf", the next
    // push renames the token to "Aragorn", and resolution can no longer
    // find any token called "Gandalf". The token unmaps itself seconds
    // after being mapped, and auto-match will not re-pair it because a
    // pairing already exists. A feature that quietly broke the feature
    // that replaced it.
    //
    // It is also simply not the extension's business: the GM named that
    // token, and the tracker's name is already shown against the marker
    // in the pairing panel, which is where it is needed.
    //
    // Below the threshold the interpolation has effectively arrived, so
    // this also stops the ticking once everything is at rest -- no
    // endless sub-pixel writes to a scene nobody is moving.
    const moving = dist > MIN_MOVE_SCENE_UNITS;
    const held = Boolean(batch && batch.index.has(itemId));

    if (!seg) {
      // A jump. Deliberately NOT through the interaction: this wants to
      // be a real single-step move that persists, and an interaction is
      // only a local override. If the batch is holding this token it
      // has to let go first, or it would keep overriding the position
      // about to be written.
      if (held) { wantRebuild = true; continue; }
      if (moving) {
        updates.push({ id: itemId, position: scenePoint });
        sentScene[key] = scenePoint;
      }
      continue;
    }

    // Animated motion. Stay in the batch through a brief pause, so a
    // hesitation mid-drag does not cost a rebuild, then drop out.
    if (!moving) {
      idleTicks[key] = (idleTicks[key] || 0) + 1;
      if (idleTicks[key] < INTERACTION_IDLE_TICKS && held) {
        animating.push({ key, itemId, scenePoint, item: targetItem });
      }
      continue;
    }
    idleTicks[key] = 0;
    animating.push({ key, itemId, scenePoint, item: targetItem });
  }

  // ---- one interaction for everything that is animating -------------
  //
  // Decided once per tick over the whole set rather than per token, so
  // the tokens share a single interaction and therefore a single
  // network snapshot: two minis moved together arrive together on the
  // projector instead of one after the other.
  const wantIds = animating.map((a) => a.itemId).sort();
  const wantKey = batchKey(wantIds);

  if (batch && !wantRebuild) {
    // Retire before Owlbear's 30s expiry, which would otherwise stop
    // sending to other clients while still updating locally -- silent,
    // and one-sided. Committing also lets attachments catch up, since
    // the interaction fast path skips hierarchy processing.
    if ((now - batch.startedAt) >= INTERACTION_REARM_MS) wantRebuild = true;
    // Membership changed: a token started or finished moving.
    else if (batch.key !== wantKey) wantRebuild = true;
  }

  if (batch && wantRebuild) {
    closeBatch(batchCommits()).catch(() => {});
  } else if (batch) {
    try {
      // ONE dispatch carrying every moving token.
      batch.update((draft) => {
        for (const a of animating) {
          const i = batch.index.get(a.itemId);
          if (i !== undefined) draft[i].position = a.scenePoint;
        }
      });
      for (const a of animating) sentScene[a.key] = a.scenePoint;
    } catch (e) {
      // It died under us. Drop it; the next tick falls back to scene
      // writes while a replacement opens.
      batch = null;
    }
  }

  if (!batch && animating.length) {
    // Opening is a round trip, so keep the tokens moving through the
    // scene API meanwhile rather than dropping the start of a move.
    openBatch(animating.map((a) => a.item), now);
    for (const a of animating) {
      updates.push({ id: a.itemId, position: a.scenePoint });
      sentScene[a.key] = a.scenePoint;
    }
  }

  if (updates.length === 0) return;
  const byId = new Map(updates.map((u) => [u.id, u]));
  const wroteAt = performance.now();
  await OBR.scene.items.updateItems(
    updates.map((u) => u.id),
    (items) => {
      for (const item of items) {
        const u = byId.get(item.id);
        if (!u) continue;
        item.position = u.position;
      }
    }
  );
  // The one cost in this loop that is not ours. If it exceeds the tick
  // interval the loop cannot run at the configured rate no matter what,
  // and the ceiling on smoothness is Owlbear's write path rather than
  // anything tunable here -- worth being able to tell those apart.
  const wrote = performance.now() - wroteAt;
  pushWriteMs = pushWriteMs ? 0.8 * pushWriteMs + 0.2 * wrote : wrote;
}

function startPushLoop() {
  if (pushTimer) return;
  // One tick at a time. setInterval does not wait for an async callback,
  // so a tick slower than the interval used to be joined by the next one
  // rather than replaced by it, and they then interleaved around their
  // awaits. Two consequences, both of them visible as bad motion:
  // renderVel is a finite difference over (now - lastRenderAt), so a
  // second tick entering microseconds after the first measured a
  // near-zero dt and produced a garbage velocity, which the NEXT leg
  // then inherited as its starting tangent; and two updateItems calls
  // could land out of order, putting an older position on the map after
  // a newer one. Skipping the overlapping tick keeps the loop honest --
  // it simply runs slower, which pushRateHz now reports.
  pushTimer = setInterval(() => {
    if (_pushInFlight) return;
    _pushInFlight = true;
    pushTick()
      .catch(() => {})
      .finally(() => { _pushInFlight = false; });
  }, PUSH_INTERVAL_MS);
}

async function pushPositions() {
  // A projector client reports its view and nothing else. Two clients
  // both writing positions would fight over the same tokens, and this
  // one exists to be looked at, not to drive.
  if (isProjectorClient) return;
  if (travelling) return;
  updateTargets();
  await refreshAnchorContext();
  startPushLoop();
}

function mmPerUnit(unit) {
  // Owlbear Rodeo grid units -- mm equivalents for the auto-zoom math.
  // Confirmed real unit strings via the SDK docs: "ft" and "m" (the
  // default/metric options OBR's own grid settings UI offers); "in" and
  // "cm" included defensively for custom scales. Falls back to feet
  // (the SDK's own default) with a console warning rather than silently
  // guessing wrong with no trace, if an unrecognised unit ever appears.
  const table = { ft: 304.8, m: 1000, in: 25.4, cm: 10, mi: 1609344, km: 1000000 };
  if (!(unit in table)) {
    console.warn(`Unrecognised grid unit "${unit}", assuming feet`);
    return table.ft;
  }
  return table[unit];
}

// ---------------------------------------------------------------------
// Auto-zoom: align OBR's grid to the physical token's real base size
// ---------------------------------------------------------------------
// There used to be a second implementation here that measured the
// projected grid through the camera (POST /api/grid/measure). It is gone:
// the near-IR bandpass filter makes projector light invisible to the
// camera by design, so there was no longer a grid for it to find, and it
// could only ever report "no grid pattern found". The analytic version
// below needs no camera at all.
const TOKEN_BASE_MM = 40.0;   // physical base diameter -- keep in sync with
                               // tracker/vision/geometry.py's RingGeometry.base_d_mm
                               // (the PRINTED marker is 38mm; the physical base it
                               // sits on, which is what should visually match one
                               // grid cell, is 40mm)

// Analytic auto-zoom: no camera measurement, from the play-area size.
//
// The geometry is fully determined without any measurement:
//
//   the projector throws the whole OBR viewport onto the play area, so
//     screen px per real mm  =  viewport px / play-area mm
//   a grid cell is dpi scene px, shown at `scale` screen px per scene px,
//     so its real size is     dpi * scale / (screen px per mm)
//   setting that equal to TOKEN_BASE_MM and solving:
//     scale = TOKEN_BASE_MM * (screen px per mm) / dpi
//
// One assumption, and it is load-bearing: the projected image fills the
// calibrated play area. It is checked below rather than trusted -- the
// two axes give an independent estimate of screen-px-per-mm each, and if
// the projection does NOT line up with the play area they disagree.
async function runAutoZoomFromPlayArea(statusEl) {
  if (!playAreaMm) {
    statusEl.textContent =
      "Need the tracker connected and the play area calibrated first " +
      "(this reads the play-area size from /api/tokens).";
    return;
  }
  const [widthMm, heightMm] = playAreaMm;

  let vw, vh, dpi;
  try {
    [vw, vh, dpi] = await Promise.all([
      OBR.viewport.getWidth(),
      OBR.viewport.getHeight(),
      OBR.scene.grid.getDpi(),
    ]);
  } catch (e) {
    statusEl.textContent = `Auto-zoom failed reading the viewport: ${e.message}`;
    return;
  }
  if (!(dpi > 0) || !(vw > 0) || !(vh > 0)) {
    statusEl.textContent =
      `Auto-zoom failed: viewport ${vw}x${vh}, grid dpi ${dpi} -- ` +
      "is a scene open with its grid configured?";
    return;
  }

  const pxPerMmX = vw / widthMm;
  const pxPerMmY = vh / heightMm;
  // Relative disagreement between the two axes. Zero when the viewport
  // and the play area have the same aspect ratio, which is what "the
  // projection fills the play area" implies.
  const skew = Math.abs(pxPerMmX - pxPerMmY) / Math.min(pxPerMmX, pxPerMmY);
  const pxPerMm = 0.5 * (pxPerMmX + pxPerMmY);

  const newScale = (TOKEN_BASE_MM * pxPerMm) / dpi;
  if (!isFinite(newScale) || newScale <= 0) {
    statusEl.textContent = `Auto-zoom computed a nonsense scale (${newScale}); aborted.`;
    return;
  }

  // Scale ONLY -- deliberately not viewport position. Re-centring would
  // slide the map under minis that have not moved, which is exactly the
  // "tokens walk across the map when you pan" problem; choosing what is
  // under the table is a separate, deliberate action.
  try {
    await OBR.viewport.setScale(newScale);
  } catch (e) {
    statusEl.textContent = `Auto-zoom could not apply the scale: ${e.message}`;
    return;
  }

  // Changing the scale changes how much map the projector covers, so any
  // projector rect captured at the OLD scale is now wrong -- it would
  // place every token against an area the projector no longer shows.
  // While sync view is on the projector is following this client, so the
  // rect can simply be re-read; otherwise it has to be re-pinned, and
  // saying so is better than leaving a silently stale calibration behind.
  let rectNote = "";
  if (syncViewActive) {
    await captureProjectorRect("re-read after auto-zoom");
    rectNote = " Projector view re-read at the new zoom.";
  } else if (projectorRect) {
    projectorRect = null;
    try {
      await OBR.scene.setMetadata({ [PROJECTOR_RECT_KEY]: undefined });
    } catch (e) { /* best effort */ }
    describeProjector();
    rectNote = " The stored projector view was captured at the old zoom "
      + "and has been cleared -- switch sync view on once to recapture "
      + "it at the new zoom.";
  }

  // Reported PER AXIS on purpose. (dpi * newScale) / pxPerMm would just
  // give TOKEN_BASE_MM back -- it is the equation above rearranged, so it
  // would read as a confirmation while actually being an identity that
  // holds no matter how wrong the inputs are. Against each axis's own
  // px/mm it is a real measurement: the two differ by exactly the skew,
  // so a reader can see what the single chosen scale actually achieves in
  // each direction.
  const cellMmX = (dpi * newScale) / pxPerMmX;
  const cellMmY = (dpi * newScale) / pxPerMmY;
  let msg =
    `Done: 1 cell now measures ${cellMmX.toFixed(1)}mm across and ` +
    `${cellMmY.toFixed(1)}mm down on the table (target ${TOKEN_BASE_MM}mm). ` +
    `Play area ${widthMm}x${heightMm}mm shown in a ${vw}x${vh}px viewport, ` +
    `grid dpi ${dpi}, scale ${newScale.toFixed(4)}.`
    + rectNote;
  if (skew > 0.02) {
    msg +=
      ` WARNING: the two axes disagree by ${(100 * skew).toFixed(1)}% ` +
      `(${pxPerMmX.toFixed(3)} vs ${pxPerMmY.toFixed(3)} px/mm), so the ` +
      `projected image probably does not line up with the calibrated ` +
      `play area. Treat this zoom as approximate until that is fixed.`;
  }
  statusEl.textContent = msg;
}

// ---------------------------------------------------------------------
// Projector view
// ---------------------------------------------------------------------
const PROJECTOR_RECT_KEY = "com.physicaltokentracker/projectorRect";

// Where a projector client advertises what it is actually showing.
//
// The host cannot work this out for itself. Sync view copies position
// and zoom between clients but NOT window size, and the SDK exposes no
// way to read another client's viewport -- Player carries id,
// connectionId, role, selection, name, color, syncView and metadata,
// and nothing about its window. So a host deriving the projector's rect
// from its OWN viewport is right only while the two windows happen to
// be the same pixel size.
//
// Measured on this table: same width, ~4% difference in height, which
// put every token's vertical position out by up to a centimetre -- zero
// at the middle of the short side and growing symmetrically towards
// both edges, because the two views share a centre and differ only in
// how far they reach from it.
//
// Player metadata is the one channel that crosses clients, so the
// projector publishes its OWN visible rect here and the host uses it
// verbatim. Publishing the rect rather than the pixel size is
// deliberate: a rect needs no assumption about whether sync matches
// centres or corners, nor that the zoom is identical. It is simply what
// that client can see.
const PROJECTOR_CLIENT_KEY = "com.physicaltokentracker/projectorClient";
// How often a projector client re-publishes. Each write is a network
// round trip, so this is not the animation rate -- the view only moves
// when someone pans, and the host interpolates between whatever it has.
const PROJECTOR_PUBLISH_MS = 200;
// Below this, a change is not worth a write.
const PROJECTOR_RECT_EPS = 0.5;

function readProjectorPx(meta) {
  const v = meta && meta[ROOM_PROJECTOR_PX_KEY];
  const ok = v && v.w > 0 && v.h > 0;
  const changed = ok
    ? (!projectorViewportPx || projectorViewportPx.w !== v.w
       || projectorViewportPx.h !== v.h)
    : Boolean(projectorViewportPx);
  projectorViewportPx = ok ? { w: v.w, h: v.h, at: v.at } : null;
  if (changed) describeProjector();
}

// Remember a projector size the moment one is reported, so the panel
// that measured it never has to be opened again.
async function persistProjectorPx(px) {
  if (!px || !(px.w > 0) || !(px.h > 0)) return;
  if (projectorViewportPx
      && projectorViewportPx.w === px.w && projectorViewportPx.h === px.h) {
    return;                       // already stored; no write
  }
  projectorViewportPx = { w: px.w, h: px.h, at: Date.now() };
  try {
    await OBR.room.setMetadata({
      [ROOM_PROJECTOR_PX_KEY]: projectorViewportPx,
    });
  } catch (e) {
    console.error("Could not remember the projector size:", e);
  }
  describeProjector();
}

function rectsDiffer(a, b) {
  if (!a || !b) return true;
  return Math.abs(a.x - b.x) > PROJECTOR_RECT_EPS
      || Math.abs(a.y - b.y) > PROJECTOR_RECT_EPS
      || Math.abs(a.w - b.w) > PROJECTOR_RECT_EPS
      || Math.abs(a.h - b.h) > PROJECTOR_RECT_EPS;
}

async function publishProjectorRect() {
  if (!isProjectorClient) return;
  let rect = null;
  try { rect = await visibleSceneRect(); } catch (e) { return; }
  if (!rect || !rectsDiffer(rect, _lastPublishedRect)) return;
  _lastPublishedRect = rect;
  try {
    const size = viewportSizeCached();
    await OBR.player.setMetadata({
      [PROJECTOR_CLIENT_KEY]: {
        rect,
        // The durable half. A rect is only true for the current pan; the
        // window size is what lets the host carry on once this panel is
        // closed.
        px: size ? { w: size.w, h: size.h } : null,
        at: Date.now(),
      },
    });
  } catch (e) {
    console.error("Could not advertise the projector view:", e);
  }
}

function startProjectorPublishing() {
  if (_publishTimer) return;
  _publishTimer = setInterval(() => {
    publishProjectorRect().catch(() => {});
  }, PROJECTOR_PUBLISH_MS);
}

function stopProjectorPublishing() {
  if (_publishTimer) { clearInterval(_publishTimer); _publishTimer = null; }
  _lastPublishedRect = null;
  // Withdraw the advertisement, so a host does not go on trusting a
  // rect from a client that has stopped being the projector.
  OBR.player.setMetadata({ [PROJECTOR_CLIENT_KEY]: undefined })
    .catch(() => {});
}

// The scene rectangle currently visible in THIS client's viewport,
// obtained by asking the SDK to convert the two screen corners rather
// than by reconstructing the transform from getPosition()/getScale().
//
// That reconstruction is what put every token in the top-left corner of
// the map. ViewportTransform is just {position, scale} with no stated
// convention, and this assumed position was the scene coordinate at the
// screen origin, so the visible rect was read as position..position+
// size/scale. Owlbear means the opposite -- position is where the scene
// origin lands ON SCREEN -- which makes the real top-left -position/scale.
// With a position near zero that lands everything at scene (0, 0), and
// any small viewport change jitters it.
//
// inverseTransformPoint is the host app's own screen->scene conversion,
// so it is right under either convention and cannot drift from it. The
// lesson is narrower than "use the SDK": do not re-derive a transform
// whose convention is not written down anywhere.
// Viewport pixel size, cached and refreshed OFF the hot path.
//
// getWidth()/getHeight() describe the Owlbear canvas, which changes only
// when the window is resized -- not when the map is panned or zoomed --
// so reading them per refresh spent a whole round trip on two numbers
// that are almost always unchanged.
//
// They cannot be folded into the same Promise.all as the corner
// conversions below, because those DEPEND on them: asking where the
// bottom-right corner is requires knowing where it is. So rather than
// pay a serial hop, the size is never awaited in the steady state at
// all -- the cached value is returned immediately and a refresh is
// kicked off in the background. That holds the awaited cost at exactly
// one parallel batch of two on every refresh, including the ones where
// the cache has expired. Being up to VP_SIZE_TTL_MS out of date costs
// nothing unless the window is resized, and then it self-corrects within
// that window.
let _vpSize = null;
let _vpSizeAt = 0;
let _vpSizeInFlight = false;
const VP_SIZE_TTL_MS = 2000;

async function fetchViewportSize() {
  const [w, h] = await Promise.all([
    OBR.viewport.getWidth(),
    OBR.viewport.getHeight(),
  ]);
  if (!(w > 0) || !(h > 0)) return null;
  _vpSize = { w, h };
  _vpSizeAt = performance.now();
  return _vpSize;
}

function viewportSizeCached() {
  const stale = !_vpSize || (performance.now() - _vpSizeAt) >= VP_SIZE_TTL_MS;
  if (stale && !_vpSizeInFlight) {
    _vpSizeInFlight = true;
    fetchViewportSize()
      .catch(() => {})
      .finally(() => { _vpSizeInFlight = false; });
  }
  return _vpSize;      // null only until the very first fetch resolves
}

// The scene rectangle currently visible in THIS client's viewport,
// obtained by asking the SDK to convert the two screen corners rather
// than by reconstructing the transform from getPosition()/getScale().
//
// That reconstruction is what put every token in the top-left corner of
// the map. ViewportTransform is just {position, scale} with no stated
// convention, and this assumed position was the scene coordinate at the
// screen origin. Owlbear means the opposite -- position is where the
// scene origin lands ON SCREEN -- which makes the real top-left
// -position/scale. inverseTransformPoint is the host app's own
// screen->scene conversion, so it is right under either convention. The
// lesson is narrower than "use the SDK": do not re-derive a transform
// whose convention is not written down anywhere.
//
// One round trip, every time: the size comes from the cache above, so
// the two corner conversions are the only thing awaited. Every await here is
// a postMessage into the parent frame, and while the map is actively
// being panned that frame is busy drawing -- so an extra serial hop
// showed up directly as tokens lagging behind the map.
// Screen pixels per scene unit, cached and refreshed OFF the hot path.
//
// Same treatment as the viewport size above and for the same reason:
// deriving the projector's rect needs it on every tick, it only changes
// when someone zooms, and an awaited round trip per tick into a parent
// frame that is busy drawing is exactly what made following a moving
// map choppy before.
let _vpScale = null;
let _vpScaleAt = 0;
let _vpScaleInFlight = false;

function viewportScaleCached() {
  const stale = !_vpScale || (performance.now() - _vpScaleAt) >= VP_SIZE_TTL_MS;
  if (stale && !_vpScaleInFlight) {
    _vpScaleInFlight = true;
    OBR.viewport.getScale()
      .then((sc) => { if (sc > 0) { _vpScale = sc; _vpScaleAt = performance.now(); } })
      .catch(() => {})
      .finally(() => { _vpScaleInFlight = false; });
  }
  return _vpScale;
}

// This client's visible rect -> the projector's, using the remembered
// window size.
//
// The two views share a CENTRE: that is not an assumption plucked out of
// the air, it is what the fault this fixes proved. Tokens were exact
// down the middle of the short side and wrong by equal and opposite
// amounts at its two edges, which only happens if both clients are
// centred on the same scene point and differ in how far they reach from
// it. Corners-matching would have put the error at zero against one
// edge instead.
//
// Still the second choice, behind a live advertisement, because that
// needs no such reasoning.
function projectorRectFromStoredPx(mine) {
  const px = projectorViewportPx;
  const scale = viewportScaleCached();
  if (!px || !mine || !(scale > 0)) return null;
  const w = px.w / scale, h = px.h / scale;
  return {
    x: mine.x + mine.w / 2 - w / 2,
    y: mine.y + mine.h / 2 - h / 2,
    w, h,
  };
}

async function visibleSceneRect() {
  // Only the first call ever awaits the size; after that it is served
  // from cache and refreshed behind our back.
  const size = viewportSizeCached() || await fetchViewportSize();
  if (!size) return null;
  const [tl, br] = await Promise.all([
    OBR.viewport.inverseTransformPoint({ x: 0, y: 0 }),
    OBR.viewport.inverseTransformPoint({ x: size.w, y: size.h }),
  ]);
  const rect = { x: tl.x, y: tl.y, w: br.x - tl.x, h: br.y - tl.y };
  if (!(rect.w > 0) || !(rect.h > 0)) return null;
  return rect;
}

// Pick up a projector client's advertised rect, if one is present.
//
// Only OTHER clients are considered. This machine's own advertisement is
// in the same party metadata, and trusting it here would simply be the
// old behaviour wearing a new key -- a host reading its own viewport
// back and calling it the projector's.
function readReportedProjectorRect(players) {
  if (!Array.isArray(players)) return;
  let found = null;
  for (const pl of players) {
    if (!pl || pl.id === OBR.player.id) continue;
    const adv = pl.metadata && pl.metadata[PROJECTOR_CLIENT_KEY];
    const r = adv && adv.rect;
    if (r && r.w > 0 && r.h > 0) {
      found = r;
      // Keep the size, not just this moment's rect.
      if (adv.px) persistProjectorPx(adv.px).catch(() => {});
      break;
    }
  }
  const had = Boolean(reportedProjectorRect);
  reportedProjectorRect = found;
  if (had !== Boolean(found)) describeProjector();
}

// The rect to place tokens against, best source first.
//
// A projector client's own report beats anything derived here, because
// it is the only one that accounts for that window's size. Falling back
// to this client's viewport is correct only when the two windows match,
// which is why it is the fallback and not the rule.
async function resolveProjectorRect() {
  // 1. A projector client is reporting right now. Exact, and free of
  //    any reasoning about how sync relates two viewports.
  if (reportedProjectorRect) return reportedProjectorRect;
  // 2. Its size is remembered from when it last did, so the panel that
  //    measured it does not have to stay open.
  const mine = syncViewActive ? await visibleSceneRect() : projectorRect;
  const derived = projectorRectFromStoredPx(mine);
  if (derived) return derived;
  // 3. Nothing known about the projector: assume it matches this
  //    window, which is right only when it does.
  return mine;
}

async function captureProjectorRect(reason) {
  const rect = await visibleSceneRect();
  if (!rect) return false;
  projectorRect = rect;
  try {
    await OBR.scene.setMetadata({ [PROJECTOR_RECT_KEY]: rect });
  } catch (e) {
    console.error("Could not persist the projector rect:", e);
  }
  describeProjector(reason);
  return true;
}

// Owlbear's sync view makes the players' viewports follow the GM's. So
// while it is ON the projector is showing exactly what this client shows,
// and the projector rect can simply be re-read every poll. The moment it
// goes OFF the projector FREEZES at whatever was on screen at that
// instant -- which is precisely the rect captured on the last tick before
// the transition. That is why this watches the flag rather than asking
// the operator to remember to press a button after every sync.
// Sync state is tracked from the EVENT PAYLOADS, synchronously, and the
// transition is decided before any await. That matters for the one-shot
// "Sync View" button, which fires two changes milliseconds apart (on,
// then immediately off).
//
// The previous version ignored the payloads and re-queried
// getSyncView() inside an async handler. Both invocations then awaited,
// and by the time either resolved the query returned the FINAL value --
// false -- so each saw wasActive false, reading false, and neither
// detected a transition. Nothing was captured, and a one-shot sync moved
// the projector while the stored rect silently kept pointing at the old
// view. The persistent toggle worked only because its two events are
// seconds apart and cannot race.
let _syncMine = false;
let _syncOthers = false;

function onSyncFlagsChanged() {
  const active = Boolean(_syncMine || _syncOthers);
  if (active === syncViewActive) return;
  syncViewActive = active;
  if (active) {
    describeProjector();
  } else {
    // Sync just ended: the projector is parked on what we are showing.
    captureProjectorRect("captured when sync view ended").catch((e) =>
      console.error("Could not capture the projector view:", e));
  }
}

function watchSyncView() {
  // Both halves matter. OBR.party is the OTHER players in the room -- it
  // does not include this client -- so a GM who has switched their own
  // sync view on to broadcast their view does not appear in it at all.
  // Watching only the party left syncViewActive permanently false on the
  // very client driving the projector.
  OBR.player.onChange((pl) => {
    _syncMine = Boolean(pl && pl.syncView);
    onSyncFlagsChanged();
  });
  OBR.party.onChange((players) => {
    _syncOthers = Array.isArray(players) && players.some((pl) => pl.syncView);
    readReportedProjectorRect(players);
    onSyncFlagsChanged();
  });
  Promise.all([
    OBR.player.getSyncView().catch(() => false),
    OBR.party.getPlayers().catch(() => []),
  ]).then(([mine, players]) => {
    _syncMine = Boolean(mine);
    _syncOthers = players.some((pl) => pl.syncView);
    syncViewActive = Boolean(_syncMine || _syncOthers);
    readReportedProjectorRect(players);
    describeProjector();
  });
}

// A one-shot sync performed HERE rather than in Owlbear's own UI, so the
// projector rect is captured in the same breath. Toggling sync on and
// straight back off is exactly what "sync once" does -- followers jump to
// this view, then stop following and stay there -- and it is also exactly
// the manual sequence that was already known to work.
//
// This exists because Owlbear's own one-shot Sync View button does NOT
// touch the syncView flag -- confirmed by testing, after the SDK bundle
// turned out to be a re-export stub that could not settle it either way.
// It moves the projector while changing no state an extension can see:
// there is no viewport event, and another client's viewport cannot be
// read. So that button is unusable here no matter how the listeners are
// written, and this is the supported one-shot path.
const SYNC_SETTLE_MS = 400;

// animateTo resolves as soon as the move is accepted, not when the
// camera has arrived, so confirming where we ended up has to wait the
// travel out -- reading straight away measures a frame mid-flight.
const VIEW_SETTLE_MS = 400;

async function syncProjectorToThisView(statusEl) {
  statusEl.textContent = "Syncing the projector to this view...";
  try {
    await OBR.player.setSyncView(true);
    // Give followers time to actually arrive before releasing them;
    // un-syncing too early would park them mid-animation.
    await new Promise((r) => setTimeout(r, SYNC_SETTLE_MS));
    await OBR.player.setSyncView(false);
  } catch (e) {
    statusEl.textContent = `Could not sync the projector: ${e.message}`;
    return;
  }
  // The off-transition above should already have captured it; doing it
  // again is harmless and covers the case where the flag never changed.
  const ok = await captureProjectorRect("synced to this view");
  if (!ok) {
    statusEl.textContent =
      "Synced, but the viewport could not be read -- is a scene open?";
  }
}

// The inverse of syncProjectorToThisView: move THIS client's view to the
// rectangle the projector is parked on, leaving the projector alone.
//
// Refreshing the tab or panning away leaves the operator looking
// somewhere other than the table, and there is no way back to it by eye
// -- the stored rect is the only record of where the projector points.
//
// animateTo rather than animateToBounds: fitting bounds leaves this view
// on a slightly padded version of the rect, so pressing "sync projector
// to this view" afterwards would push that padding onto the projector
// and ratchet the zoom outwards on every round trip. An exact transform
// round-trips cleanly.
async function alignThisViewToProjector(statusEl) {
  if (syncViewActive) {
    statusEl.textContent =
      "Sync view is ON, so the projector already mirrors this view -- "
      + "moving here would move the projector with it. Switch sync off first.";
    return;
  }
  if (!projectorRect) {
    statusEl.textContent =
      "No projector view stored yet, so there is nothing to go back to.";
    return;
  }
  const r = projectorRect;
  const size = viewportSizeCached() || await fetchViewportSize();
  if (!size) {
    statusEl.textContent =
      "Could not read this window's size -- is a scene open?";
    return;
  }
  // Contain rather than fill: everything the projector shows should be on
  // screen here, even when this window is a different shape from the one
  // the rect was captured in.
  const scale = Math.min(size.w / r.w, size.h / r.h);
  const cx = r.x + r.w / 2, cy = r.y + r.h / 2;
  // `position` is where the SCENE ORIGIN lands on screen, so
  // screen = scene * scale + position. Putting the rect's centre at the
  // centre of this window solves for it directly. This is the same
  // convention visibleSceneRect's comment was written about -- having it
  // backwards is what once parked every token at scene (0, 0), so the
  // result is measured below rather than assumed.
  const position = { x: size.w / 2 - cx * scale, y: size.h / 2 - cy * scale };

  statusEl.textContent = "Going back to the projector view...";
  try {
    await OBR.viewport.animateTo({ position, scale });
  } catch (e) {
    statusEl.textContent = `Could not move this view: ${e.message}`;
    return;
  }
  await new Promise((res) => setTimeout(res, VIEW_SETTLE_MS));

  const got = await visibleSceneRect().catch(() => null);
  if (!got) {
    statusEl.textContent = "Moved to the projector view (could not confirm it).";
    return;
  }
  const off = Math.hypot((got.x + got.w / 2) - cx, (got.y + got.h / 2) - cy);
  statusEl.textContent = off <= Math.max(1, 0.01 * r.w)
    ? `Back on the projector view: ${r.w.toFixed(0)}x${r.h.toFixed(0)} scene `
      + `units at (${r.x.toFixed(0)}, ${r.y.toFixed(0)}).`
    : `Moved, but this view centres ${off.toFixed(0)} scene units away from `
      + `the projector's -- the two are not aligned.`;
}

function setProjectorClient(on) {
  isProjectorClient = Boolean(on);
  localStorage.setItem("isProjectorClient", isProjectorClient ? "1" : "0");
  if (isProjectorClient) {
    // Hand back anything this client was holding before it stops
    // pushing, or the tokens stay under a dead local override.
    closeAllInteractions();
    startProjectorPublishing();
    publishProjectorRect().catch(() => {});
  } else {
    stopProjectorPublishing();
  }
  describeProjector();
  describeAnchor();
}

function describeProjector(reason) {
  const el = document.getElementById("projectorStatus");
  if (!el) return;
  if (isProjectorClient) {
    el.textContent = "This screen is the PROJECTOR. It reports the view it "
      + "is showing and does not move tokens. Run the panel on the machine "
      + "that does the moving as well.";
    return;
  }
  if (reportedProjectorRect) {
    const r = reportedProjectorRect;
    el.textContent = `Live from the projector: `
      + `${r.w.toFixed(0)}x${r.h.toFixed(0)} scene units at `
      + `(${r.x.toFixed(0)}, ${r.y.toFixed(0)}). Its panel is open and `
      + `reporting, which is the most exact source.`;
    return;
  }
  if (projectorViewportPx) {
    const px = projectorViewportPx;
    const when = px.at ? new Date(px.at).toLocaleDateString() : "earlier";
    el.textContent = `Projector window remembered as ${px.w}x${px.h}px `
      + `(measured ${when}). Its panel does not need to be open. `
      + `Re-measure if that window is ever resized.`;
    return;
  }
  if (syncViewActive) {
    el.textContent = "Sync view is ON -- the projector mirrors this view, "
      + "so projector anchoring tracks it live.";
    return;
  }
  if (!projectorRect) {
    el.textContent = "No projector view stored yet -- switch Owlbear's sync "
      + "view on once and it is captured automatically.";
    return;
  }
  const r = projectorRect;
  el.textContent = `Projector view: ${r.w.toFixed(0)}x${r.h.toFixed(0)} scene `
    + `units at (${r.x.toFixed(0)}, ${r.y.toFixed(0)})`
    + (reason ? ` -- ${reason}.` : ".");
}

// ---------------------------------------------------------------------
// UI
// ---------------------------------------------------------------------
let lastStatusText = "Loading...";
let lastStatusClass = "ready";

function setStatus(text, cls) {
  // Remembered so Travel Mode can take over the status line and then
  // hand it back, instead of leaving a stale "Travelling" banner up.
  if (!travelling) { lastStatusText = text; lastStatusClass = cls; }
  if (travelling) { text = "Position sync PAUSED"; cls = "warn"; }
  const el = document.getElementById("status");
  if (el) {
    el.textContent = text;
    el.className = `status ${cls}`;
  }
}

function wireUi() {
  document.getElementById("connectBtn").addEventListener("click", () => {
    trackerUrl = document.getElementById("trackerUrl").value.trim();
    trackerAuth = document.getElementById("trackerAuth").value.trim();
    localStorage.setItem("trackerUrl", trackerUrl);
    localStorage.setItem("trackerAuth", trackerAuth);
    if (trackerUrl) startPolling();
  });

  document.getElementById("autoZoomCalcBtn").addEventListener("click", () => {
    runAutoZoomFromPlayArea(document.getElementById("autoZoomStatus"));
  });

  for (const el of document.querySelectorAll('input[name="anchor"]')) {
    el.checked = el.value === positionAnchor;
    el.addEventListener("change", () => {
      if (!el.checked) return;
      positionAnchor = el.value;
      localStorage.setItem("positionAnchor", positionAnchor);
      describeAnchor();
    });
  }
  describeAnchor();

  describeProjector();

  const syncBtn = document.getElementById("syncProjectorBtn");
  if (syncBtn) {
    syncBtn.addEventListener("click", async () => {
      syncBtn.disabled = true;
      try {
        await syncProjectorToThisView(
          document.getElementById("projectorStatus"));
      } finally {
        syncBtn.disabled = false;
      }
    });
  }

  const forgetPxBtn = document.getElementById("forgetProjectorPxBtn");
  if (forgetPxBtn) {
    forgetPxBtn.addEventListener("click", async () => {
      projectorViewportPx = null;
      try {
        await OBR.room.setMetadata({ [ROOM_PROJECTOR_PX_KEY]: undefined });
      } catch (e) {
        console.error("Could not forget the projector size:", e);
      }
      describeProjector();
    });
  }

  const projClientEl = document.getElementById("projectorClient");
  if (projClientEl) {
    projClientEl.checked = isProjectorClient;
    projClientEl.addEventListener("change", () => {
      setProjectorClient(projClientEl.checked);
    });
    // Apply the stored choice: a client reloaded as the projector must
    // start advertising again without being re-ticked.
    if (isProjectorClient) setProjectorClient(true);
  }

  const backBtn = document.getElementById("alignToProjectorBtn");
  if (backBtn) {
    backBtn.addEventListener("click", async () => {
      backBtn.disabled = true;
      try {
        await alignThisViewToProjector(
          document.getElementById("projectorStatus"));
      } finally {
        backBtn.disabled = false;
      }
    });
  }

  const snapEl = document.getElementById("snapSpeed");
  if (snapEl) {
    snapEl.value = String(snapSpeedMmPerS);
    snapEl.addEventListener("input", () => {
      snapSpeedMmPerS = parseFloat(snapEl.value);
      localStorage.setItem("snapSpeedMmPerS", String(snapSpeedMmPerS));
      describeSnap();
    });
  }
  describeSnap();

  const dbEl = document.getElementById("deadbandMm");
  if (dbEl) {
    dbEl.value = String(deadbandMm);
    dbEl.addEventListener("input", () => {
      deadbandMm = parseFloat(dbEl.value);
      localStorage.setItem("deadbandMm", String(deadbandMm));
      describeDeadband();
    });
  }
  describeDeadband();

  // One switch for all the explanations, so "what does everything here
  // do" does not mean opening eight disclosures by hand -- and the
  // default stays compact, which is the point of collapsing them.
  const helpBtn = document.getElementById("helpToggle");
  if (helpBtn) {
    helpBtn.addEventListener("click", () => {
      const all = [...document.querySelectorAll("details.what")];
      const anyClosed = all.some((d) => !d.open);
      for (const d of all) d.open = anyClosed;
      helpBtn.textContent = anyClosed ? "Hide all help" : "Show all help";
    });
  }

  const travelBtn = document.getElementById("travelBtn");
  if (travelBtn) {
    travelBtn.addEventListener("click", () => {
      travelling = !travelling;
      // Pausing means "stop writing positions". An interaction left open
      // would go on overriding them locally, so the tokens would not
      // actually be released until it expired.
      if (travelling) closeAllInteractions();
      describeTravel();
    });
  }
  describeTravel();
}

// The two parts of the delay this code can actually measure: how old a
// reading already was when it arrived, and how far behind the animation
// deliberately runs. Shown separately because they have different cures
// -- the first is the tracker's frame cost, the second is the price of
// interpolating at all, and only the second is tunable here.
function lagLabel() {
  const parts = [];
  if (serverAgeMs >= 1) parts.push(`${Math.round(serverAgeMs)}ms server`);
  if (sampleIntervalMs >= 1) parts.push(`${Math.round(sampleIntervalMs)}ms smoothing`);
  return parts.length ? `, lag ${parts.join(" + ")}` : "";
}

// How many animation frames a token is actually getting, and what the
// scene write costs. Separate from lagLabel because this is not delay --
// it is resolution. A leg can be timed perfectly and still look like a
// jump if it is drawn twice.
function motionLabel() {
  if (!(pushRateHz >= 1)) return "";
  const steps = sampleIntervalMs
    ? (sampleIntervalMs / 1000) * pushRateHz : 0;
  // Which path the motion is going out by. Worth showing because the two
  // behave differently at the far end -- an interaction is interpolated
  // by the receiving client, a scene write is not -- so "is it actually
  // using interactions" is the first thing to ask if the projector looks
  // worse than this screen.
  const live = batch ? batch.ids.length : 0;
  return `, ${Math.round(pushRateHz)}Hz motion`
    + (steps ? ` (${steps.toFixed(1)} steps/sample)` : "")
    + (live ? `, ${live} interactive` : "")
    + (pushWriteMs >= 1 ? `, ${Math.round(pushWriteMs)}ms write` : "");
}

function describeSnap() {
  const el = document.getElementById("snapStatus");
  if (!el) return;
  if (!(snapSpeedMmPerS > 0)) {
    el.textContent = "Always glide -- every move is animated, including "
      + "picking a mini up and putting it down somewhere else.";
    return;
  }
  // Expressed as something a hand can be compared against, since mm/s
  // on its own means nothing at the table.
  const acrossMs = (905 / snapSpeedMmPerS) * 1000;
  el.textContent = `Jump instead of gliding above ${snapSpeedMmPerS}mm/s `
    + `-- the speed of crossing the play area in `
    + `${(acrossMs / 1000).toFixed(1)}s. Moves slower than that still `
    + `glide. (A hand carrying a mini measures 130-350mm/s.)`;
}

function describeDeadband() {
  const el = document.getElementById("deadbandStatus");
  if (!el) return;
  if (!(deadbandMm > 0)) {
    el.textContent = "Off -- every reading is used, including measurement "
      + "noise (about 0.4mm typical, up to ~2mm).";
    return;
  }
  el.textContent = "Holding still until a token moves more than "
    + `${deadbandMm.toFixed(1)}mm `
    + `(${(100 * deadbandMm / TOKEN_BASE_MM).toFixed(0)}% of a token base).`;
}

function describeTravel() {
  const btn = document.getElementById("travelBtn");
  const st = document.getElementById("travelStatus");
  if (btn) {
    btn.textContent = travelling
      ? "Resume position sync" : "Pause position sync";
  }
  if (st) {
    st.textContent = travelling
      ? "PAUSED -- nothing is being written to the scene. Move the map "
        + "however you like, then resume."
      : "Running -- token positions are being written to the scene.";
  }
  setStatus(
    travelling ? "Position sync PAUSED" : lastStatusText,
    travelling ? "warn" : lastStatusClass);
}

function describeAnchor() {
  const el = document.getElementById("anchorStatus");
  if (!el) return;
  el.textContent = positionAnchor === "viewport"
    ? "Anchored to THIS client's view -- tokens follow the table through "
      + "pan and zoom, and panning moves them across the map."
    : "Anchored to the map -- tokens hold their map position; keep the "
      + "projecting view at its calibrated home for physical alignment.";
}

// Signature of everything renderMappingUI() actually draws. The poll
// loop calls that function every 150ms, and it rebuilds the list from
// innerHTML = "" -- so an open <select> had its DOM node destroyed and
// replaced under the operator's cursor within 150ms of being clicked,
// which closes the dropdown instantly and made token assignment
// impossible. Re-rendering only when the content has really changed
// fixes that; the extra guard below covers the case where the content
// changes WHILE a dropdown is open.
function mappingSignature() {
  return JSON.stringify([
    latestPhysicalTokens.map((t) => [t.marker_id, t.name]),
    virtualTokens.map((v) => [v.id, itemName(v)]),
    // The durable pairing, not the derived one: a name that resolves to
    // a different id tells the operator nothing, but a changed NAME is a
    // real change to what the row says.
    mappingByName,
  ]);
}
let _renderedSignature = null;

function renderMappingUI() {
  const container = document.getElementById("mappingList");
  if (!container) return;

  const sig = mappingSignature();
  if (sig === _renderedSignature) return;

  // Never yank the list out from under an open dropdown, even if
  // something else changed -- the operator is mid-assignment. It will be
  // redrawn on the next poll after the select loses focus.
  const active = document.activeElement;
  if (active && active.tagName === "SELECT" && container.contains(active)) {
    return;
  }
  _renderedSignature = sig;
  container.innerHTML = "";

  if (latestPhysicalTokens.length === 0) {
    container.innerHTML = '<p class="hint">No tokens detected yet.</p>';
    return;
  }

  for (const pt of latestPhysicalTokens) {
    const key = String(pt.marker_id);
    const row = document.createElement("div");
    row.className = "mapping-row";

    const label = document.createElement("span");
    label.className = "mapping-label";
    label.textContent = pt.name || `#${pt.marker_id}`;
    // The name comes from the tracker, so say where to change it rather
    // than leaving a bare id looking like something to fix here.
    label.title = pt.name
      ? `Marker ${pt.marker_id}, named "${pt.name}" in the tracker dashboard`
      : `Marker ${pt.marker_id} has no name yet -- set one in the tracker `
        + `dashboard and it will pair up by itself`;
    row.appendChild(label);

    const select = document.createElement("select");
    const none = document.createElement("option");
    none.value = "";
    none.textContent = "(unmapped)";
    select.appendChild(none);

    // Options are keyed by NAME, because that is what gets stored. An
    // unnamed token cannot be paired durably -- there would be nothing
    // to match on in the next scene -- so it is offered but disabled,
    // with the reason visible rather than the row just not working.
    const seen = new Set();
    for (const vt of virtualTokens) {
      const n = itemName(vt).trim();
      const opt = document.createElement("option");
      if (!n) {
        opt.value = "";
        opt.textContent = `(unnamed ${vt.id.slice(0, 6)}) -- name it first`;
        opt.disabled = true;
      } else if (seen.has(n.toLowerCase())) {
        continue;                  // duplicate name; first one already listed
      } else {
        seen.add(n.toLowerCase());
        opt.value = n;
        opt.textContent = n;
      }
      select.appendChild(opt);
    }

    const chosen = mappingByName[key];
    // A stored name whose token is not in this scene stays selected and
    // is marked, rather than silently resetting to (unmapped) -- the
    // pairing is still real, it just has nothing to drive right now.
    if (chosen && !seen.has(String(chosen).trim().toLowerCase())) {
      const ghost = document.createElement("option");
      ghost.value = String(chosen);
      ghost.textContent = `${chosen} -- not in this scene`;
      select.appendChild(ghost);
    }
    select.value = chosen ? String(chosen) : "";
    select.addEventListener("change", () => {
      if (select.value) mappingByName[key] = select.value;
      else delete mappingByName[key];
      resolveMapping();
      saveMappingDebounced();
    });
    row.appendChild(select);

    container.appendChild(row);
  }
}
