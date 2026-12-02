// Display rotation vs. where a click actually lands.
//
// Rotating the feed is cosmetic, but the preview is also where play-area
// corners are clicked, and those are defined in NATIVE CAMERA PIXELS.
// So a quarter turn must change what the operator SEES and nothing at
// all about what a click MEANS. Getting that backwards is the same
// class of fault that has already produced a wrong play area twice in
// this project, so the mapping is pinned rather than eyeballed.
//
// These mirror the two functions in dashboard.js. Run: node rotation.test.mjs
const ROTS = [0, 90, 180, 270];

function displayToSource(rot, a, b) {
  switch (rot) {
    case 90:  return { u: b, v: 1 - a };
    case 180: return { u: 1 - a, v: 1 - b };
    case 270: return { u: 1 - b, v: a };
    default:  return { u: a, v: b };
  }
}
function sourceToDisplay(rot, u, v) {
  switch (rot) {
    case 90:  return { a: 1 - v, b: u };
    case 180: return { a: 1 - u, b: 1 - v };
    case 270: return { a: v, b: 1 - u };
    default:  return { a: u, b: v };
  }
}

let fail = 0;
const check = (n, c) => { console.log(`  ${c ? "ok  " : "FAIL"}  ${n}`); if (!c) fail++; };
const near = (x, y) => Math.abs(x - y) < 1e-12;

// --- the two directions are actually inverses ------------------------
{
  let worst = 0;
  for (const rot of ROTS) {
    for (let i = 0; i <= 10; i++) {
      for (let j = 0; j <= 10; j++) {
        const u = i / 10, v = j / 10;
        const d = sourceToDisplay(rot, u, v);
        const s = displayToSource(rot, d.a, d.b);
        worst = Math.max(worst, Math.abs(s.u - u), Math.abs(s.v - v));
      }
    }
  }
  console.log(`  worst round-trip error over 4 rotations x 121 points: ${worst}`);
  // Not exact equality: 1 - (1 - 0.3) is not 0.3 in binary floating
  // point. A tolerance far below one source pixel is what matters --
  // 1e-12 of a 3840px frame is four nanometres of table.
  check("source -> display -> source is the identity", worst < 1e-12);
}

// --- a turn must not move the play area ------------------------------
// THE property. The operator clicks the same physical table corner with
// the view turned; the native pixel recorded must be identical, because
// the camera never moved.
{
  const nat = { w: 3840, h: 2160 };
  const corner = { x: 499, y: 137 };          // a real measured corner
  const u = corner.x / nat.w, v = corner.y / nat.h;
  const got = ROTS.map((rot) => {
    const d = sourceToDisplay(rot, u, v);     // where it appears now
    const s = displayToSource(rot, d.a, d.b); // clicking it there
    return { rot, x: s.u * nat.w, y: s.v * nat.h };
  });
  for (const g of got) {
    console.log(`  at ${String(g.rot).padStart(3)}deg a click on that corner `
              + `records (${g.x.toFixed(1)}, ${g.y.toFixed(1)})`);
  }
  check("the same table corner records the same camera pixel at every rotation",
        got.every((g) => near(g.x, corner.x) && near(g.y, corner.y)));
}

// --- the turn is the one the eye expects -----------------------------
// Clockwise. The source's top-left must walk around the display corners
// in the clockwise order, or the button turns the picture the wrong way.
{
  const where = (rot) => sourceToDisplay(rot, 0, 0);
  const seen = ROTS.map(where).map((d) => `(${d.a},${d.b})`);
  console.log(`  source top-left appears at: ${seen.join(" -> ")}`);
  check("90deg puts the top-left corner at the top-RIGHT",
        near(where(90).a, 1) && near(where(90).b, 0));
  check("180deg puts it at the bottom-right",
        near(where(180).a, 1) && near(where(180).b, 1));
  check("270deg puts it at the bottom-left",
        near(where(270).a, 0) && near(where(270).b, 1));
}

// --- four turns is no turn -------------------------------------------
{
  let u = 0.23, v = 0.71;
  for (let i = 0; i < 4; i++) { const d = sourceToDisplay(90, u, v); u = d.a; v = d.b; }
  console.log(`  after four 90deg turns: (${u}, ${v})`);
  check("four quarter turns return to the start", near(u, 0.23) && near(v, 0.71));
}

console.log(fail ? `\n  ${fail} FAILED` : "\n  all rotation checks passed");
process.exit(fail ? 1 : 0);
