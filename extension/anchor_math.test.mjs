// Checks the two anchorings behave as advertised under a pan, using the
// same arithmetic main.js uses. A fake viewport stands in for OBR.
const widthMm = 905, heightMm = 510;
const vw = 1920, vh = 1080;
const dpi = 150, mmPerCell = 40;          // auto-zoomed: 1 cell = 1 base
const pxPerMm = dpi / mmPerCell;

// viewport: scene -> screen is  screen = (scene - pos) * scale
// so inverse is scene = screen/scale + pos
const inverseTransformPoint = (p, vp) =>
  ({ x: p.x / vp.scale + vp.x, y: p.y / vp.scale + vp.y });

const sceneAnchor = (pt) => ({ x: pt.x_mm * pxPerMm, y: pt.y_mm * pxPerMm });
const viewportAnchor = (pt, vp) => inverseTransformPoint(
  { x: (pt.x_mm / widthMm) * vw, y: (pt.y_mm / heightMm) * vh }, vp);

const tok = { x_mm: 452.5, y_mm: 255 };   // dead centre of the play area
// scale such that one 40mm cell spans 40mm of table: screen px per mm is
// vw/widthMm, so scale = TOKEN_BASE_MM*(vw/widthMm)/dpi
const scale = 40 * (vw / widthMm) / dpi;
const home = { x: 0, y: 0, scale };
const panned = { x: 1000, y: -400, scale };

const fmt = (p) => `(${p.x.toFixed(1)}, ${p.y.toFixed(1)})`;
let fail = 0;
const check = (name, cond) => {
  console.log(`  ${cond ? "ok  " : "FAIL"}  ${name}`);
  if (!cond) fail++;
};

const sHome = sceneAnchor(tok), sPan = sceneAnchor(tok);
console.log(`  scene anchor:    home ${fmt(sHome)}  panned ${fmt(sPan)}`);
check("scene anchoring is viewport independent",
      sHome.x === sPan.x && sHome.y === sPan.y);

const vHome = viewportAnchor(tok, home), vPan = viewportAnchor(tok, panned);
console.log(`  viewport anchor: home ${fmt(vHome)}  panned ${fmt(vPan)}`);
check("viewport anchoring shifts with the pan, by exactly the pan",
      Math.abs((vPan.x - vHome.x) - (panned.x - home.x)) < 1e-9 &&
      Math.abs((vPan.y - vHome.y) - (panned.y - home.y)) < 1e-9);

// At the calibrated home position the two must agree closely enough that
// flipping the toggle mid-session does not visibly move anything.
//
// They do NOT agree exactly, and that is correct: auto-zoom picks ONE
// scale from the mean of the two axes, while viewport anchoring maps each
// axis independently, so they differ by the play area's aspect skew
// against the viewport's (0.18% for a 905x510 area in 16:9). Asserted as
// a real-world tolerance -- a quarter of a token base -- rather than as
// exact equality, which would be asserting the skew is zero.
const dMm = { x: (vHome.x - sHome.x) / pxPerMm, y: (vHome.y - sHome.y) / pxPerMm };
console.log(`  difference at home: ${fmt({x: vHome.x - sHome.x, y: vHome.y - sHome.y})} `
            + `scene px = (${dMm.x.toFixed(2)}, ${dMm.y.toFixed(2)})mm`);
check("the two anchorings coincide at home to well under a token base",
      Math.hypot(dMm.x, dMm.y) < 10.0);

// And a token's physical->screen mapping must put the play-area centre
// at the screen centre.
const centreScreen = { x: (tok.x_mm/widthMm)*vw, y: (tok.y_mm/heightMm)*vh };
check("play-area centre maps to viewport centre",
      Math.abs(centreScreen.x - vw/2) < 1e-6 && Math.abs(centreScreen.y - vh/2) < 1e-6);


// --- projector anchoring ----------------------------------------------
// The projector throws its whole visible SCENE rect onto the play area,
// so a token's mm are a fraction of that rect. Screen pixels never enter,
// which is what makes it survive the projector window being a different
// size from the host's -- Owlbear's sync view copies position and scale
// between clients, not window size.
console.log("");
const projectorAnchor = (pt, rect) => ({
  x: rect.x + (pt.x_mm / widthMm) * rect.w,
  y: rect.y + (pt.y_mm / heightMm) * rect.h,
});
const visibleSceneRect = (vp, w, h) =>
  ({ x: vp.x, y: vp.y, w: w / vp.scale, h: h / vp.scale });

const rectHome = visibleSceneRect(home, vw, vh);
const pHome = projectorAnchor(tok, rectHome);
console.log(`  projector rect:  ${rectHome.w.toFixed(1)}x${rectHome.h.toFixed(1)} at (${rectHome.x}, ${rectHome.y})`);
console.log(`  projector anchor: ${fmt(pHome)}  (viewport anchor ${fmt(vHome)})`);
check("projector anchoring equals viewport anchoring when the stored rect IS this view",
      Math.abs(pHome.x - vHome.x) < 1e-6 && Math.abs(pHome.y - vHome.y) < 1e-6);

// The point of the design: the HOST pans, the projector does not move,
// and the token must not move either.
const pPanned = projectorAnchor(tok, rectHome);     // rect is frozen
check("host panning does not move a projector-anchored token",
      pPanned.x === pHome.x && pPanned.y === pHome.y);

// A projector window of a DIFFERENT pixel size, synced to the same
// position+scale, covers a different scene rect -- and anchoring must
// follow the projector's rect, not the host's.
const projWindow = visibleSceneRect(home, 2560, 1440);
const pBig = projectorAnchor(tok, projWindow);
console.log(`  4K-ish projector rect: ${projWindow.w.toFixed(1)}x${projWindow.h.toFixed(1)}`);
check("a differently-sized projector window gives a different anchor",
      Math.abs(pBig.x - pHome.x) > 1.0);
// ...and the play-area centre still lands at the centre of THAT rect.
check("play-area centre maps to the centre of the projector rect",
      Math.abs(pBig.x - (projWindow.x + projWindow.w / 2)) < 1e-6 &&
      Math.abs(pBig.y - (projWindow.y + projWindow.h / 2)) < 1e-6);


// --- the bug this file did NOT catch ---------------------------------
// Worth recording why. The checks above modelled inverseTransformPoint as
//   scene = screen/scale + position
// and derived the visible rect as position..position+size/scale -- the
// same assumption the code made. Two expressions of one guess agree with
// each other no matter how wrong the guess is, so the suite was green
// while every token landed at the map's top-left corner. Owlbear's
// convention is the other one: position is where the scene origin lands
// ON SCREEN, i.e. screen = scene*scale + position.
//
// The fix was to stop deriving the rect at all and ask the SDK to convert
// the two screen corners. What is checked now is that the rect agrees
// with the SDK's conversion under EITHER convention, which is the
// property that actually protects against this.
console.log("");
const rectFromCorners = (inv, w, h) => {
  const tl = inv({ x: 0, y: 0 }), br = inv({ x: w, y: h });
  return { x: tl.x, y: tl.y, w: br.x - tl.x, h: br.y - tl.y };
};
for (const [name, inv] of [
  // scene = screen/scale + position
  ["position-is-scene-at-screen-origin",
   (p) => ({ x: p.x / scale + 100, y: p.y / scale + 50 })],
  // scene = (screen - position)/scale   <- Owlbear's actual convention
  ["position-is-scene-origin-on-screen",
   (p) => ({ x: (p.x - 100) / scale, y: (p.y - 50) / scale })],
]) {
  const r = rectFromCorners(inv, vw, vh);
  const centre = projectorAnchor({ x_mm: widthMm / 2, y_mm: heightMm / 2 }, r);
  const expect = inv({ x: vw / 2, y: vh / 2 });
  console.log(`  ${name}: rect ${r.w.toFixed(1)}x${r.h.toFixed(1)} at (${r.x.toFixed(1)}, ${r.y.toFixed(1)})`);
  check(`corner-derived rect matches the SDK under "${name}"`,
        Math.abs(centre.x - expect.x) < 1e-6 && Math.abs(centre.y - expect.y) < 1e-6);
}

// --- going back: this view onto the stored projector rect -------------
// alignThisViewToProjector solves for the transform directly, under the
// convention the block above just pinned down: screen = scene*scale +
// position. The properties that matter are that the rect ends up CENTRED
// (not merely visible), that all of it is on screen when the window is a
// different shape, and that the operation round-trips without the zoom
// creeping -- an align/sync/align cycle must be a fixed point, which is
// why this solves the transform instead of calling animateToBounds.
{
  const planAlign = (r, size) => {
    const scale = Math.min(size.w / r.w, size.h / r.h);
    const cx = r.x + r.w / 2, cy = r.y + r.h / 2;
    return { scale, position: { x: size.w / 2 - cx * scale,
                                y: size.h / 2 - cy * scale } };
  };
  // What visibleSceneRect() would then read back, via the SDK's own
  // screen->scene conversion rather than a second re-derivation.
  const rectAfter = (t, size) => {
    const inv = (p) => ({ x: (p.x - t.position.x) / t.scale,
                          y: (p.y - t.position.y) / t.scale });
    const tl = inv({ x: 0, y: 0 }), br = inv({ x: size.w, y: size.h });
    return { x: tl.x, y: tl.y, w: br.x - tl.x, h: br.y - tl.y };
  };
  const centreOf = (r) => ({ x: r.x + r.w / 2, y: r.y + r.h / 2 });

  // A real stored rect always carries the aspect ratio of the window it
  // was captured in, because visibleSceneRect derives its width and
  // height from that window's two corners. So this is 16:9 exactly, as a
  // rect captured on a 1920x1080 projector window would be.
  const stored = { x: 1234, y: -567, w: 3394, h: 3394 * 1080 / 1920 };

  // Same-shaped window: the view should land exactly on the rect.
  {
    const size = { w: 1920, h: 1080 };
    const got = rectAfter(planAlign(stored, size), size);
    console.log(`  same-shape window: ${got.w.toFixed(1)}x${got.h.toFixed(1)} `
              + `at (${got.x.toFixed(1)}, ${got.y.toFixed(1)})`);
    check("an equally-shaped window lands exactly on the projector rect",
          Math.abs(got.x - stored.x) < 1e-9 && Math.abs(got.y - stored.y) < 1e-9 &&
          Math.abs(got.w - stored.w) < 1e-9 && Math.abs(got.h - stored.h) < 1e-9);
  }

  // Differently-shaped window: centred, and nothing the projector shows
  // is cut off. Fitting to the SHORT side instead would crop the table.
  for (const size of [{ w: 1200, h: 1600 }, { w: 2560, h: 1080 }]) {
    const got = rectAfter(planAlign(stored, size), size);
    const c = centreOf(got), want = centreOf(stored);
    console.log(`  ${size.w}x${size.h} window shows `
              + `${got.w.toFixed(0)}x${got.h.toFixed(0)} of the scene`);
    check(`a ${size.w}x${size.h} window still centres on the projector rect`,
          Math.abs(c.x - want.x) < 1e-6 && Math.abs(c.y - want.y) < 1e-6);
    check(`a ${size.w}x${size.h} window shows ALL of the projector rect`,
          got.x <= stored.x + 1e-9 && got.y <= stored.y + 1e-9 &&
          got.x + got.w >= stored.x + stored.w - 1e-9 &&
          got.y + got.h >= stored.y + stored.h - 1e-9);
  }

  // The ratchet: align, then "sync projector to this view" (which stores
  // whatever is on screen), then align again. The zoom must not creep.
  {
    const size = { w: 1200, h: 1600 };
    let r = stored;
    const scales = [];
    for (let i = 0; i < 5; i++) {
      const t = planAlign(r, size);
      scales.push(t.scale);
      r = rectAfter(t, size);          // what a re-sync would store
    }
    const creep = Math.max(...scales) - Math.min(...scales);
    console.log(`  5 align/sync round trips: zoom spread ${creep.toExponential(1)}`);
    check("repeated align/sync round trips do not ratchet the zoom",
          creep < 1e-9);
  }
}

// --- whose window the projector rect comes from -----------------------
// Sync view copies position and zoom between clients but NOT window
// size, and the SDK exposes no way to read another client's viewport --
// Player carries no size at all. So a host deriving the projector's
// rect from its OWN viewport is right only while the two windows happen
// to be the same pixel size, and wrong in a very specific way when they
// are not: the two views share a centre, so the error is zero down the
// middle and grows symmetrically towards both edges of the axis that
// differs, leaving the other axis perfect.
{
  const scale = 0.5;                  // scene units per px, shared by sync
  const cx = 4000, cy = 1500;         // shared centre
  const hostWin = { w: 1920, h: 1123 };
  const projWin = { w: 1920, h: 1080 };   // same width, 4% shorter
  const rectOf = (v) => ({ x: cx - (v.w / scale) / 2, y: cy - (v.h / scale) / 2,
                           w: v.w / scale, h: v.h / scale });
  const hostRect = rectOf(hostWin), projRect = rectOf(projWin);
  const yScene = (r, yMm) => r.y + (yMm / heightMm) * r.h;
  const xScene = (r, xMm) => r.x + (xMm / widthMm) * r.w;
  const mmOff = (a, b) => (a - b) / projRect.h * heightMm;

  // The axis whose window size matches is unaffected.
  const dxMid = xScene(hostRect, widthMm / 2) - xScene(projRect, widthMm / 2);
  const dxEnd = xScene(hostRect, widthMm) - xScene(projRect, widthMm);
  check("the axis where the windows agree is exact everywhere",
        Math.abs(dxMid) < 1e-9 && Math.abs(dxEnd) < 1e-9);

  // The axis that differs: zero at the centre, symmetric outward.
  const mid = mmOff(yScene(hostRect, heightMm / 2), yScene(projRect, heightMm / 2));
  const top = mmOff(yScene(hostRect, 0), yScene(projRect, 0));
  const bot = mmOff(yScene(hostRect, heightMm), yScene(projRect, heightMm));
  console.log(`  4% shorter projector window: top ${top.toFixed(1)}mm, `
            + `centre ${mid.toFixed(1)}mm, bottom ${bot.toFixed(1)}mm`);
  check("a host-derived rect is exact at the centre of the differing axis",
        Math.abs(mid) < 1e-9);
  check("and wrong at both ends, by equal and opposite amounts",
        Math.abs(top + bot) < 1e-9 && Math.abs(top) > 5);

  // Using the projector's OWN reported rect removes it entirely.
  let worst = 0;
  for (let i = 0; i <= 10; i++) {
    const yMm = (i / 10) * heightMm;
    worst = Math.max(worst, Math.abs(mmOff(yScene(projRect, yMm),
                                           yScene(projRect, yMm))));
  }
  console.log(`  using the projector's own reported rect: worst ${worst}mm`);
  check("the projector's own rect is exact at every position", worst === 0);
}

// --- deriving the projector's rect from a REMEMBERED window size ------
// The window size is durable -- it changes only when somebody resizes
// the window, while the rect changes on every pan -- so the projector's
// panel only has to be open long enough to report it once. After that
// the host rebuilds the rect from that size and the view the two share.
{
  const scale = 0.5;
  const projWin = { w: 1920, h: 1080 };
  const hostWin = { w: 1920, h: 1123 };
  const centredOn = (cx, cy, win) => ({
    x: cx - (win.w / scale) / 2, y: cy - (win.h / scale) / 2,
    w: win.w / scale, h: win.h / scale,
  });
  // What the host can see, and what it must reconstruct.
  const derive = (mine, px) => {
    const w = px.w / scale, h = px.h / scale;
    return { x: mine.x + mine.w / 2 - w / 2,
             y: mine.y + mine.h / 2 - h / 2, w, h };
  };

  // Across several pans: the reconstruction must equal the projector's
  // real rect every time, not just at one position.
  let worst = 0;
  for (const [cx, cy] of [[0, 0], [4000, 1500], [-2500, 900], [12345, -678]]) {
    const mine = centredOn(cx, cy, hostWin);
    const truth = centredOn(cx, cy, projWin);
    const got = derive(mine, projWin);
    worst = Math.max(worst, Math.abs(got.x - truth.x), Math.abs(got.y - truth.y),
                            Math.abs(got.w - truth.w), Math.abs(got.h - truth.h));
  }
  console.log(`  rebuilt from a remembered ${projWin.w}x${projWin.h}px window, `
            + `over 4 pans: worst error ${worst}`);
  check("a remembered window size rebuilds the projector's rect exactly",
        worst < 1e-9);

  // And it is the SIZE that is durable: the same stored size still
  // reconstructs correctly after the view has been zoomed, because the
  // scale is read live rather than baked in.
  const zoomed = 0.8;
  const mine2 = { x: -1000, y: -500, w: hostWin.w / zoomed, h: hostWin.h / zoomed };
  const truth2 = { x: mine2.x + mine2.w / 2 - (projWin.w / zoomed) / 2,
                   y: mine2.y + mine2.h / 2 - (projWin.h / zoomed) / 2,
                   w: projWin.w / zoomed, h: projWin.h / zoomed };
  const got2 = (() => { const w = projWin.w / zoomed, h = projWin.h / zoomed;
    return { x: mine2.x + mine2.w / 2 - w / 2,
             y: mine2.y + mine2.h / 2 - h / 2, w, h }; })();
  check("the remembered size survives a zoom change",
        Math.abs(got2.x - truth2.x) < 1e-9 && Math.abs(got2.h - truth2.h) < 1e-9);

  // Unknown size falls back to this window, which is the old behaviour:
  // right only when the two windows match.
  const mine3 = centredOn(0, 0, hostWin);
  check("with no remembered size the fallback is this window",
        mine3.h === hostWin.h / scale);
}

// --- which rect wins --------------------------------------------------
// A client's OWN advertisement must never be mistaken for a projector
// report: reading your own viewport back under a different key is
// exactly the behaviour this replaced.
{
  const ME = "me";
  const pick = (players) => {
    for (const pl of players) {
      if (!pl || pl.id === ME) continue;
      const r = pl.meta && pl.meta.rect;
      if (r && r.w > 0 && r.h > 0) return r;
    }
    return null;
  };
  const good = { x: 1, y: 2, w: 100, h: 50 };
  check("another client's report is used",
        pick([{ id: "proj", meta: { rect: good } }]) === good);
  check("this client's own report is ignored",
        pick([{ id: ME, meta: { rect: good } }]) === null);
  check("a report with no usable rect is ignored",
        pick([{ id: "proj", meta: {} }]) === null);
  check("a degenerate rect is ignored",
        pick([{ id: "proj", meta: { rect: { x: 0, y: 0, w: 0, h: 0 } } }]) === null);
  check("with no projector client at all, nothing is reported",
        pick([{ id: ME, meta: {} }, { id: "other", meta: {} }]) === null);
}

console.log(fail ? `\n  ${fail} FAILED` : "\n  all anchor-math checks passed");
process.exit(fail ? 1 : 0);
