// Marker-to-token pairing: room scoped, keyed by NAME, derived per scene.
//
// The old model stored marker id -> ITEM ID in SCENE metadata and pruned
// entries whose id was missing from the current scene. Every part of
// that loses the pairing: ids are per-scene so a new scene never
// matches, scene metadata does not travel to the next scene anyway, and
// the pruner persisted deletions triggered merely by a scene not having
// loaded yet -- which is both the "mapping is not persistent" report and
// why syncing stopped while the camera still saw every marker.
//
// These mirror main.js: itemName(), resolveMapping(), autoMatchByName().

let fail = 0;
const check = (n, c) => { console.log(`  ${c ? "ok  " : "FAIL"}  ${n}`); if (!c) fail++; };

const itemName = (i) => (i.text && i.text.plainText) || i.name || "";

function resolveMapping(mappingByName, virtualTokens) {
  const byName = new Map();
  for (const vt of virtualTokens) {
    const n = itemName(vt).trim().toLowerCase();
    if (n && !byName.has(n)) byName.set(n, vt.id);
  }
  const out = {};
  for (const [markerId, name] of Object.entries(mappingByName)) {
    const id = byName.get(String(name).trim().toLowerCase());
    if (id) out[markerId] = id;
  }
  return out;
}

function autoMatchByName(mappingByName, tracked, virtualTokens) {
  let changed = false;
  const taken = new Set(
    Object.values(mappingByName).map((n) => String(n).trim().toLowerCase()));
  for (const pt of tracked) {
    const key = String(pt.marker_id);
    if (mappingByName[key] || !pt.name) continue;
    const want = String(pt.name).trim().toLowerCase();
    if (taken.has(want)) continue;
    const m = virtualTokens.find((vt) => itemName(vt).trim().toLowerCase() === want);
    if (m) { mappingByName[key] = itemName(m); taken.add(want); changed = true; }
  }
  return changed;
}

// --- a new scene pairs itself up by name ------------------------------
{
  const pairing = { "4": "Aragorn", "1": "Legolas" };
  const sceneA = [{ id: "itemA1", name: "Aragorn" }, { id: "itemA2", name: "Legolas" }];
  const sceneB = [{ id: "zzz999", name: "Legolas" }, { id: "qqq111", name: "Aragorn" }];

  const inA = resolveMapping(pairing, sceneA);
  const inB = resolveMapping(pairing, sceneB);
  console.log(`  scene A: ${JSON.stringify(inA)}`);
  console.log(`  scene B: ${JSON.stringify(inB)}`);
  check("resolves in the scene it was made in", inA["4"] === "itemA1");
  check("resolves in a DIFFERENT scene with different item ids",
        inB["4"] === "qqq111" && inB["1"] === "zzz999");
  check("the durable pairing itself never changed",
        pairing["4"] === "Aragorn" && Object.keys(pairing).length === 2);
}

// --- an empty or still-loading scene must not destroy anything --------
// This is the exact failure that wiped the mapping: resolution against
// no items must yield nothing WITHOUT touching the stored pairing, so it
// comes back as soon as the items do.
{
  const pairing = { "4": "Aragorn" };
  const duringLoad = resolveMapping(pairing, []);
  check("an empty scene resolves to nothing",
        Object.keys(duringLoad).length === 0);
  check("...and leaves the stored pairing intact", pairing["4"] === "Aragorn");
  const afterLoad = resolveMapping(pairing, [{ id: "late", name: "Aragorn" }]);
  check("...so it resolves again once the items arrive",
        afterLoad["4"] === "late");
}

// --- auto-match fills gaps only ---------------------------------------
{
  const pairing = { "4": "Gandalf" };          // deliberate manual choice
  const tracked = [{ marker_id: 4, name: "Aragorn" }, { marker_id: 2, name: "Gimli" }];
  const items = [{ id: "i1", name: "Aragorn" }, { id: "i2", name: "Gimli" },
                 { id: "i3", name: "Gandalf" }];
  autoMatchByName(pairing, tracked, items);
  check("a manual pairing is never overridden by auto-match",
        pairing["4"] === "Gandalf");
  check("an unpaired marker is matched by its tracker name",
        pairing["2"] === "Gimli");
}

// --- two markers must not capture the same token ----------------------
{
  const pairing = {};
  const tracked = [{ marker_id: 1, name: "Goblin" }, { marker_id: 2, name: "Goblin" }];
  const items = [{ id: "g1", name: "Goblin" }];
  autoMatchByName(pairing, tracked, items);
  const paired = Object.keys(pairing).length;
  console.log(`  two markers both named "Goblin", one token -> ${paired} paired`);
  check("only one marker claims a token of that name", paired === 1);
}

// --- name matching is forgiving about case and padding ----------------
{
  const pairing = { "3": " aragorn " };
  const items = [{ id: "ok", name: "Aragorn" }];
  check("matching ignores case and surrounding spaces",
        resolveMapping(pairing, items)["3"] === "ok");
}

// --- text items expose their name differently -------------------------
{
  const pairing = { "5": "Sign" };
  const items = [{ id: "t1", name: "", text: { plainText: "Sign" } }];
  check("a token whose name lives in text.plainText still matches",
        resolveMapping(pairing, items)["5"] === "t1");
}

// --- unnamed tokens cannot be paired durably --------------------------
{
  const pairing = {};
  autoMatchByName(pairing, [{ marker_id: 0, name: "Hero" }],
                  [{ id: "anon", name: "" }]);
  check("an unnamed token is not auto-paired (nothing to match on later)",
        Object.keys(pairing).length === 0);
}

// --- stale marker state is pruned, but not on a single blink ---------
// Per-marker interpolation state has to be dropped when a mini leaves
// the table, or pushTick keeps working on a marker nothing is driving.
// But dropping it on ONE missing frame would discard the leg in
// progress and make the token snap on return rather than glide, so the
// prune waits for a sustained absence.
{
  const STALE_MS = 3000;
  function makePruner() {
    const target = {}, lastSeen = {};
    return {
      target,
      tick(now, reportedIds) {
        for (const id of reportedIds) { lastSeen[id] = now; target[id] = true; }
        for (const k of Object.keys(target)) {
          const seen = lastSeen[k];
          if (seen !== undefined && (now - seen) < STALE_MS) continue;
          delete target[k]; delete lastSeen[k];
        }
      },
    };
  }

  const p = makePruner();
  p.tick(0, ["1", "2"]);
  check("both markers tracked while reported",
        Object.keys(p.target).sort().join() === "1,2");

  // marker 2 blinks out for a few frames
  p.tick(100, ["1"]);
  p.tick(200, ["1"]);
  p.tick(300, ["1", "2"]);
  check("a brief dropout does NOT discard the marker's state",
        Object.keys(p.target).sort().join() === "1,2");

  // ...now it is genuinely gone
  for (let t = 400; t <= 400 + STALE_MS + 200; t += 100) p.tick(t, ["1"]);
  console.log(`  after ${STALE_MS}ms absent: tracked = `
            + `${Object.keys(p.target).sort().join() || "(none)"}`);
  check("a sustained absence does discard it",
        Object.keys(p.target).join() === "1");
}

// --- the rename that ate its own pairing ------------------------------
// An earlier build copied the tracker's name onto the paired token. With
// pairing keyed by name, that renamed the very thing it was keyed on:
// pair marker 4 ("Aragorn") to a token called "Gandalf", store
// "Gandalf", rename the token to "Aragorn", and nothing called "Gandalf"
// exists any more. The token unmapped itself seconds after being mapped,
// and auto-match would not re-pair it because a pairing already existed.
{
  // Reproduce the break.
  const pairing = { "4": "Gandalf" };
  const renamed = [{ id: "tok", name: "Aragorn" }];   // renamed by old build
  check("the stale pairing resolves to nothing (the reported bug)",
        Object.keys(resolveMapping(pairing, renamed)).length === 0);

  const tracked = [{ marker_id: 4, name: "Aragorn" }];
  check("auto-match will not fix it, because a pairing already exists",
        autoMatchByName({ ...pairing }, tracked, renamed) === false);

  // The repair pass, mirroring repairRenamedPairings().
  function repair(mappingByName, resolved, tracked, virtualTokens) {
    let changed = false;
    const claimed = new Set(Object.values(resolved));
    const byName = new Map();
    for (const vt of virtualTokens) {
      const n = itemName(vt).trim().toLowerCase();
      if (n && !byName.has(n)) byName.set(n, vt);
    }
    for (const pt of tracked) {
      const key = String(pt.marker_id);
      const stored = mappingByName[key];
      if (!stored || resolved[key] || !pt.name) continue;
      const cand = byName.get(String(pt.name).trim().toLowerCase());
      if (!cand || claimed.has(cand.id)) continue;
      if (String(stored).trim().toLowerCase()
          === String(pt.name).trim().toLowerCase()) continue;
      mappingByName[key] = itemName(cand);
      claimed.add(cand.id);
      changed = true;
    }
    return changed;
  }

  const fixing = { "4": "Gandalf" };
  const resolved = resolveMapping(fixing, renamed);
  check("the repair pass re-points it", repair(fixing, resolved, tracked, renamed));
  check("...to the name the token actually has now", fixing["4"] === "Aragorn");
  check("...so it resolves again",
        resolveMapping(fixing, renamed)["4"] === "tok");

  // It must NOT touch a deliberate pairing whose token is merely absent
  // from this scene -- that one has to keep waiting, not get hijacked.
  const absent = { "4": "Gandalf" };
  const otherScene = [{ id: "x", name: "Someone Else" }];
  const r2 = resolveMapping(absent, otherScene);
  check("a pairing whose token is simply absent is left alone",
        repair(absent, r2, tracked, otherScene) === false
        && absent["4"] === "Gandalf");

  // Nor steal a token another marker already drives.
  const two = { "4": "Gandalf", "1": "Aragorn" };
  const items = [{ id: "a", name: "Aragorn" }];
  const r3 = resolveMapping(two, items);
  check("it will not steal a token another marker already holds",
        repair(two, r3, tracked, items) === false && two["4"] === "Gandalf");
}

console.log(fail ? `\n  ${fail} FAILED` : "\n  all mapping checks passed");
process.exit(fail ? 1 : 0);
