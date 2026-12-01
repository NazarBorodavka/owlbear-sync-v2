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

console.log(fail ? `\n  ${fail} FAILED` : "\n  all mapping checks passed");
process.exit(fail ? 1 : 0);
