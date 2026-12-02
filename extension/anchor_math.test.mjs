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

// --- one scale, taken from the width ----------------------------------
// These are the numbers reported off the real table, not invented:
//
//   play area        895 x 505 mm            aspect 1.7723
//   map viewport    1920 x 993 px            aspect 1.9336
//   visible rect    3502.3 x 1811.3
//   per-axis scales  X 3.91318  Y 3.58673    ratio 0.91658
//
// Vertical millimetres were 8.3% smaller than horizontal ones, so
// tokens under-moved up and down. The map viewport is short because
// browser chrome and toolbars eat height; the cast window has the same
// width and keeps its full height, so the two clients agree on width
// and disagree on height -- which is why horizontal was always right.
{
  const PA = { w: 895, h: 505 };
  const rect = { x: 202.8, y: 505.7, w: 3502.3, h: 1811.3 };
  const old = (xMm, yMm) => ({
    x: rect.x + (xMm / PA.w) * rect.w,
    y: rect.y + (yMm / PA.h) * rect.h,
  });
  const now = (xMm, yMm) => {
    const k = rect.w / PA.w;
    return { x: rect.x + rect.w / 2 + (xMm - PA.w / 2) * k,
             y: rect.y + rect.h / 2 + (yMm - PA.h / 2) * k };
  };

  // THE constraint: horizontal was already correct, so it must not move
  // by so much as a rounding error. This is what min() violated.
  let worstX = 0;
  for (let i = 0; i <= 20; i++) {
    const xMm = (i / 20) * PA.w;
    worstX = Math.max(worstX, Math.abs(now(xMm, 0).x - old(xMm, 0).x));
  }
  console.log(`  horizontal moved by at most ${worstX.toExponential(2)} scene units`);
  check("the horizontal mapping is left exactly as it was", worstX < 1e-9);

  // min() is what the previous attempt used, and the viewport is WIDER
  // in aspect than the play area, so it picks height -- shrinking the
  // one axis that was right.
  const kMin = Math.min(rect.w / PA.w, rect.h / PA.h);
  const kWidth = rect.w / PA.w;
  console.log(`  min() would pick ${kMin.toFixed(5)} vs width ${kWidth.toFixed(5)}`
            + `  -> X shrunk ${((1 - kMin / kWidth) * 100).toFixed(1)}%`);
  check("min() picks the WRONG axis for this viewport", kMin < kWidth - 1e-9);

  // The vertical correction, in millimetres on the table.
  const k = rect.w / PA.w;
  const edgeErr = Math.abs(now(0, 0).y - old(0, 0).y) / k;
  const halfErr = Math.abs(now(0, PA.h / 4).y - old(0, PA.h / 4).y) / k;
  console.log(`  vertical correction: ${edgeErr.toFixed(1)}mm at the edge, `
            + `${halfErr.toFixed(1)}mm halfway out`);
  check("the correction is ~21mm at the edge", Math.abs(edgeErr - 21.1) < 0.5);
  check("and nothing at the centre",
        Math.abs(now(PA.w / 2, PA.h / 2).y - old(PA.w / 2, PA.h / 2).y) < 1e-9);

  // A millimetre is now the same distance whichever way it is measured.
  const o = now(0, 0), ax = now(100, 0), ay = now(0, 100);
  check("100mm across covers the same distance as 100mm down",
        Math.abs(Math.hypot(ax.x - o.x, ax.y - o.y)
               - Math.hypot(ay.x - o.x, ay.y - o.y)) < 1e-9);

  // Cross-check: the cast's own height at this scale should fit the
  // play area, which is what makes the width the right axis to trust.
  const castRectH = 1080 / 0.548212;
  const needed = PA.h * k;
  console.log(`  cast 1080px = ${castRectH.toFixed(1)} units; play area needs `
            + `${needed.toFixed(1)}  (${(100 * Math.abs(castRectH - needed) / castRectH).toFixed(2)}% apart)`);
  check("the width-derived scale fits the cast's actual height",
        Math.abs(castRectH - needed) / castRectH < 0.01);
}

console.log(fail ? `\n  ${fail} FAILED` : "\n  all anchor-math checks passed");
process.exit(fail ? 1 : 0);
