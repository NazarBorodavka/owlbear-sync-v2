/* Dashboard: thin client over the REST API in tracker/web/app.py. No
 * build step, no framework -- this is an operator setup/monitoring tool
 * used rarely (mostly during initial calibration), not a high-frequency
 * UI, so plain DOM calls are the right amount of complexity. */

// Credentials are prompted once and cached in localStorage, not
// hardcoded -- a hardcoded "admin"/"admin" would silently 401 on every
// API call for anyone who (reasonably) changed TRACKER_USER/
// TRACKER_PASSWORD away from the defaults, with no obvious reason why.
function getAuth() {
  let user = localStorage.getItem("dashboardUser");
  let pass = localStorage.getItem("dashboardPass");
  if (!user || !pass) {
    user = prompt("Tracker username:", "admin") || "admin";
    pass = prompt("Tracker password:", "") || "";
    localStorage.setItem("dashboardUser", user);
    localStorage.setItem("dashboardPass", pass);
  }
  return { user, pass };
}

function authHeader() {
  const { user, pass } = getAuth();
  return "Basic " + btoa(`${user}:${pass}`);
}

function resetAuth() {
  localStorage.removeItem("dashboardUser");
  localStorage.removeItem("dashboardPass");
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      Authorization: authHeader(),
      ...(options.headers || {}),
    },
  });
  if (res.status === 401) {
    resetAuth();
    throw new Error("authentication failed -- re-enter credentials and try again");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `${res.status} ${res.statusText}`);
  return data;
}

// ---------------------------------------------------------------------
// Camera + preview
// ---------------------------------------------------------------------
const preview = document.getElementById("preview");
// Which image the preview is showing. The rectified view is what the
// tracker reads; the raw view is the full camera frame, and is the only
// one on which clicking play-area corners makes sense -- the corners are
// defined in RAW camera pixels, so clicking them on an already-rectified
// image would be defining the crop in terms of itself.
let previewView = "rect";
// Which view the current corner clicks belong to. Their pixel
// coordinates mean nothing without it.
let cornersView = null;
let previewOverlay = true;
function feedUrl() {
  return `/video_feed?view=${previewView}&overlay=${previewOverlay ? 1 : 0}`
       + `&ts=${Date.now()}`;
}
function startFeed() { preview.src = feedUrl(); }
const overlay = document.getElementById("overlay");
const octx = overlay.getContext("2d");
let corners = [];   // clicked points, in PREVIEW pixel space

function resizeOverlay() {
  overlay.width = preview.clientWidth;
  overlay.height = preview.clientHeight;
  drawCorners();
}
window.addEventListener("resize", resizeOverlay);
preview.addEventListener("load", resizeOverlay);

// Reflects the stored/pinned camera config. The URL itself is never
// sent back by the server -- it normally embeds the camera login -- so
// this shows the redacted form and leaves the input empty, and Start
// with an empty input reuses whatever the host already has.
async function refreshCameraConfig() {
  const status = document.getElementById("cameraConfigStatus");
  const input = document.getElementById("cameraUrl");
  try {
    const cfg = await api("/api/camera");
    if (!cfg.configured) {
      status.textContent = "No camera configured yet.";
      input.disabled = false;
      input.placeholder = "rtsp://user:pass@192.168.1.60:554/h264Preview_01_main";
      return;
    }
    if (cfg.editable) {
      status.textContent = `Saved: ${cfg.url_redacted} — ` +
        `${cfg.running ? "running" : "stopped"}. ` +
        `Press Start to reuse it, or enter a new URL to replace it.`;
      input.disabled = false;
      input.placeholder = "leave empty to reuse the saved URL";
    } else {
      // Pinned by TRACKER_CAMERA_URL in compose: editing here would be
      // a lie, since the environment wins and survives a restart.
      status.textContent = `Set by TRACKER_CAMERA_URL: ${cfg.url_redacted} — ` +
        `${cfg.running ? "running" : "stopped"}. ` +
        `Change it in your compose file, not here.`;
      input.disabled = true;
      input.placeholder = "fixed by the deployment";
    }
  } catch (e) {
    status.textContent = "";
  }
}

document.getElementById("startCameraBtn").addEventListener("click", async () => {
  const input = document.getElementById("cameraUrl");
  const url = input.value.trim();
  try {
    // An empty body deliberately means "use the configured URL", so the
    // operator never has to retype a credentialed RTSP URL.
    await api("/api/camera/start", {
      method: "POST",
      body: JSON.stringify(url ? { url } : {}),
    });
    input.value = "";
    startFeed();
    refreshCameraConfig();
  } catch (e) {
    alert("Failed to start camera: " + e.message);
  }
});

document.getElementById("stopCameraBtn").addEventListener("click", async () => {
  await api("/api/camera/stop", { method: "POST" });
  preview.removeAttribute("src");
  refreshCameraConfig();
});

document.getElementById("forgetCameraBtn").addEventListener("click", async () => {
  if (!confirm("Forget the saved camera URL? You will need to re-enter it.")) return;
  await api("/api/camera", { method: "DELETE" });
  preview.removeAttribute("src");
  refreshCameraConfig();
});

// If the camera auto-started at boot, show its feed without needing a click.
(async () => {
  await refreshCameraConfig();
  try {
    const cfg = await api("/api/camera");
    if (cfg.running) startFeed();
  } catch (e) { /* not authenticated yet; the prompt flow handles it */ }
})();

overlay.addEventListener("click", (e) => {
  // Only the full camera view carries play-area corners. The hint said
  // so and nothing enforced it, so corners could be clicked on the
  // RECTIFIED image -- coordinates in an image that is itself the output
  // of the calibration being defined. The result is a valid-looking
  // calibration of the wrong quadrilateral, and the only symptom is that
  // the rectified view comes out skewed.
  if (previewView !== "raw") return;
  const rect = overlay.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  if (corners.length >= 4) corners = [];
  corners.push({ x, y });
  cornersView = previewView;
  drawCorners();
});

document.getElementById("resetCornersBtn").addEventListener("click", () => {
  corners = [];
  cornersView = null;
  drawCorners();
});

function drawCorners() {
  octx.clearRect(0, 0, overlay.width, overlay.height);
  if (corners.length === 0) return;
  octx.strokeStyle = "#4a6fd4";
  octx.fillStyle = "#4a6fd4";
  octx.lineWidth = 2;
  octx.beginPath();
  corners.forEach((c, i) => {
    octx.beginPath();
    octx.arc(c.x, c.y, 5, 0, 2 * Math.PI);
    octx.fill();
    octx.fillText(String(i + 1), c.x + 8, c.y - 8);
  });
  if (corners.length === 4) {
    octx.beginPath();
    octx.moveTo(corners[0].x, corners[0].y);
    for (let i = 1; i < 4; i++) octx.lineTo(corners[i].x, corners[i].y);
    octx.closePath();
    octx.stroke();
  }
}

// Clicked points are in PREVIEW (displayed) pixel space and must be
// converted to CAMERA-NATIVE pixels, which is what the play-area API
// defines corners in.
//
// Deliberately NOT via <img>.naturalWidth: the served preview is
// downscaled for bandwidth, so naturalWidth is the downscaled width, not
// the camera's. Using it silently placed every corner at a fraction of
// its true position and produced a badly wrong crop -- the kind of bug
// that looks like a calibration-maths error and is actually a unit
// mismatch. The server reports the real source size per view instead.
let previewSrc = {};   // view -> [native_w, native_h]

function cornersToNative() {
  // The view the corners were CLICKED in, not whichever one happens to
  // be showing when Calibrate is pressed. Those are different the moment
  // anyone clicks four corners on the full camera view and then switches
  // to the rectified view to look at the result before committing --
  // which is the obvious thing to do. The clicks were then scaled by the
  // rectified view's source size (3168x1785) instead of the camera's
  // (3840x2160) and sent as camera pixels: silently, with no error, and
  // producing a play area that is simply the wrong quadrilateral.
  const src = previewSrc[cornersView || previewView];
  if (!src) {
    // No reported source size yet: fall back to the old assumption
    // rather than silently sending preview-space numbers.
    const sx = preview.naturalWidth / preview.clientWidth;
    const sy = preview.naturalHeight / preview.clientHeight;
    return corners.map((c) => [c.x * sx, c.y * sy]);
  }
  const sx = src[0] / preview.clientWidth;
  const sy = src[1] / preview.clientHeight;
  return corners.map((c) => [c.x * sx, c.y * sy]);
}

// ---------------------------------------------------------------------
// Play-area calibration
// ---------------------------------------------------------------------
const pxPerMmInput = document.getElementById("pxPerMm");
const scaleHint = document.getElementById("scaleHint");

async function updateScaleHint() {
  const widthMm = parseFloat(document.getElementById("areaWidthMm").value);
  const heightMm = parseFloat(document.getElementById("areaHeightMm").value);
  const pxPerMm = parseFloat(pxPerMmInput.value);
  if (corners.length !== 4) {
    scaleHint.textContent = `${pxPerMm.toFixed(1)} px/mm (click 4 corners to preview accuracy)`;
    return;
  }
  try {
    const result = await api("/api/calibration/playarea/preview", {
      method: "POST",
      body: JSON.stringify({ corners: cornersToNative(), width_mm: widthMm, height_mm: heightMm, px_per_mm: pxPerMm }),
    });
    // Show the processing cost alongside the accuracy verdict: this
    // slider is quadratic in per-frame work, and on a modest server it
    // is the most effective speed control available.
    scaleHint.textContent =
      `${pxPerMm.toFixed(1)} px/mm, ${result.coverage_cm[0].toFixed(0)}x` +
      `${result.coverage_cm[1].toFixed(0)}cm -- ${result.verdict}` +
      ` | ${result.megapixels.toFixed(1)}MP/frame, ` +
      `${result.cost_vs_min.toFixed(1)}x the cheapest usable setting`;
  } catch (e) {
    scaleHint.textContent = `${pxPerMm.toFixed(1)} px/mm (${e.message})`;
  }
}
pxPerMmInput.addEventListener("input", updateScaleHint);
document.getElementById("areaWidthMm").addEventListener("input", updateScaleHint);
document.getElementById("areaHeightMm").addEventListener("input", updateScaleHint);
setInterval(updateScaleHint, 1500);

const flip180Toggle = document.getElementById("flip180Toggle");

document.getElementById("calibratePlayareaBtn").addEventListener("click", async () => {
  if (corners.length !== 4) return alert("Click all 4 corners first");
  if (cornersView !== "raw") {
    return alert("Click the 4 corners on the Full camera view first.\n\n"
      + "Play-area corners have to be in the camera's own pixels.");
  }
  const widthMm = parseFloat(document.getElementById("areaWidthMm").value);
  const heightMm = parseFloat(document.getElementById("areaHeightMm").value);
  const pxPerMm = parseFloat(pxPerMmInput.value);
  try {
    const result = await api("/api/calibration/playarea", {
      method: "POST",
      body: JSON.stringify({
        corners: cornersToNative(),
        width_mm: widthMm, height_mm: heightMm, px_per_mm: pxPerMm,
        flip_180: flip180Toggle.checked,
      }),
    });
    document.getElementById("playareaResult").textContent =
      `Calibrated: ${result.coverage_cm[0].toFixed(0)}x${result.coverage_cm[1].toFixed(0)}cm at ${result.px_per_mm.toFixed(1)}px/mm -- ${result.verdict}`;
    refreshStatus();
  } catch (e) {
    alert("Calibration failed: " + e.message);
  }
});

document.getElementById("clearPlayareaBtn").addEventListener("click", async () => {
  await api("/api/calibration/playarea", { method: "DELETE" });
  refreshStatus();
});

flip180Toggle.addEventListener("change", async () => {
  const want = flip180Toggle.checked;
  const out = document.getElementById("playareaResult");
  out.textContent = "Applying orientation...";
  try {
    const r = await api("/api/calibration/playarea/flip", {
      method: "POST",
      body: JSON.stringify({ flip_180: want }),
    });
    flip180Toggle.checked = r.flip_180;
    out.textContent = r.flip_180
      ? "Coordinates are half-turned relative to the camera. Check a token "
        + "near one corner: it should report from the corner you are "
        + "looking at."
      : "Coordinates follow the camera's own orientation.";
  } catch (e) {
    // There may be no calibration yet to re-derive; the checkbox still
    // governs the next Calibrate, so leave it where the operator put it
    // rather than snapping it back and looking broken.
    out.textContent = `Orientation will apply on the next Calibrate (${e.message}).`;
  }
});

// ---------------------------------------------------------------------
// Token names
// ---------------------------------------------------------------------
// Persistent, per-marker, and stored on the tracker rather than in a
// scene -- which is the whole point. The Owlbear extension pairs a
// marker to a scene token by NAME, so a name set here survives changing
// scene, reopening the room and refreshing the browser, none of which
// scene-scoped state does.
let nameCount = 6;          // replaced from /api/version
let knownNames = {};
let nameRowsBuilt = false;

async function loadNames() {
  try {
    const v = await fetch("/api/version").then((r) => r.json());
    if (v.codebook && v.codebook.n_ids) nameCount = v.codebook.n_ids;
  } catch (e) { /* keep the default */ }
  try {
    knownNames = await api("/api/names");
  } catch (e) {
    knownNames = {};
  }
  buildNameRows();
}

function buildNameRows() {
  const box = document.getElementById("nameList");
  if (!box || nameRowsBuilt) return;
  box.innerHTML = "";
  for (let id = 0; id < nameCount; id++) {
    const row = document.createElement("div");
    row.className = "name-row";

    const label = document.createElement("span");
    label.className = "name-id";
    label.textContent = `ID ${id}`;
    row.appendChild(label);

    const input = document.createElement("input");
    input.type = "text";
    input.placeholder = `(unnamed marker ${id})`;
    input.value = knownNames[String(id)] || "";
    input.dataset.markerId = String(id);
    // Saved on commit rather than per keystroke: every save is a disk
    // write on the tracker, and a half-typed name is not worth one.
    input.addEventListener("change", () => saveName(id, input.value));
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") input.blur();
    });
    row.appendChild(input);

    const seen = document.createElement("span");
    seen.className = "name-seen";
    seen.id = `nameSeen${id}`;
    seen.textContent = "not seen";
    row.appendChild(seen);

    box.appendChild(row);
  }
  nameRowsBuilt = true;
}

async function saveName(id, value) {
  const out = document.getElementById("namesResult");
  try {
    const r = await api(`/api/names/${id}`, {
      method: "PUT",
      body: JSON.stringify({ name: value.trim() }),
    });
    knownNames[String(id)] = r.name || "";
    out.textContent = r.name
      ? `Marker ${id} is now "${r.name}". Give the Owlbear token the same `
        + `name and they will pair up automatically.`
      : `Marker ${id} name cleared.`;
  } catch (e) {
    out.textContent = `Could not save: ${e.message}`;
  }
}

// ---------------------------------------------------------------------
// Lens calibration
// ---------------------------------------------------------------------
let chessboardCount = 0;

document.getElementById("captureChessboardBtn").addEventListener("click", async () => {
  // Captured SERVER-SIDE at full resolution. This used to draw the
  // preview <img> onto a canvas, but that preview is downscaled to 960
  // wide before it leaves the server, so the lens model was fitted at a
  // quarter of the resolution it gets applied at.
  const out = document.getElementById("lensResult");
  out.textContent = "Capturing...";
  try {
    const r = await api("/api/calibration/lens/capture", {
      method: "POST", body: JSON.stringify({}),
    });
    chessboardCount = r.count;
    document.getElementById("chessboardCount").textContent = r.count;
    out.textContent = r.found
      ? `Captured at ${r.size[0]}x${r.size[1]}. ${r.count} usable so far.`
      : `Checkerboard NOT found in that frame -- it was not kept. `
        + `Make sure the whole board is visible and well lit. `
        + `${r.count} usable so far.`;
  } catch (e) {
    out.textContent = "Capture failed: " + e.message;
  }
});

document.getElementById("calibrateLensBtn").addEventListener("click", async () => {
  if (chessboardCount < 4) return alert("Capture at least 4 frames first");
  try {
    const result = await api("/api/calibration/lens", {
      method: "POST",
      body: JSON.stringify({
        square_mm: parseFloat(document.getElementById("squareMm").value),
      }),
    });
    const at = result.calibrated_at;
    document.getElementById("lensResult").textContent =
      `Calibrated from ${result.frames_used} frames at ${at[0]}x${at[1]}, `
      + `RMS error ${result.rms_error.toFixed(3)}px. `
      + (result.rms_error < 0.5
          ? "Good."
          : "Over 0.5px -- retake with the board tilted harder and pushed "
            + "into the corners of the frame, where distortion is worst.");
    chessboardCount = 0;
    document.getElementById("chessboardCount").textContent = "0";
    refreshStatus();
  } catch (e) {
    alert("Lens calibration failed: " + e.message);
  }
});

document.getElementById("clearLensBtn").addEventListener("click", async () => {
  await api("/api/calibration/lens", { method: "DELETE" });
  await api("/api/calibration/lens/capture", { method: "DELETE" }).catch(() => {});
  chessboardCount = 0;
  document.getElementById("chessboardCount").textContent = "0";
  refreshStatus();
});

// ---------------------------------------------------------------------
// Detector calibration
// ---------------------------------------------------------------------
document.getElementById("calibrateDetectorBtn").addEventListener("click", async () => {
  const duration = parseFloat(document.getElementById("detectorDuration").value);
  const expected = parseInt(document.getElementById("detectorExpected").value, 10);
  document.getElementById("detectorResult").textContent = "Capturing...";
  try {
    const report = await api("/api/calibration/detector", {
      method: "POST",
      body: JSON.stringify({
        duration_s: duration,
        expected_count: Number.isFinite(expected) ? expected : undefined,
      }),
    });
    document.getElementById("detectorResult").textContent =
      (report.separable === false
        ? "WARNING: markers do not outscore the bare table (separable: "
          + "false). No threshold can separate them -- improve contrast "
          + "(IR filter, lighting, print) rather than retuning.\n\n"
        : "")
      + JSON.stringify(report, null, 2);
    refreshStatus();
  } catch (e) {
    document.getElementById("detectorResult").textContent = "Failed: " + e.message;
  }
});

document.getElementById("resetDetectorBtn").addEventListener("click", async () => {
  await api("/api/calibration/detector", { method: "DELETE" });
  refreshStatus();
});

// ---------------------------------------------------------------------
// Status + live tokens
// ---------------------------------------------------------------------
// Restore saved values into the form ONCE, the first time a calibrated
// status arrives.
//
// The stored calibration already carried width/height/px_per_mm, but
// nothing ever wrote them back into the inputs, so every restart showed
// the HTML defaults (600x450, 3.5) regardless of what was actually
// calibrated and in use. That is actively misleading: the numbers on
// screen disagreed with the numbers the tracker was running on, and
// re-saving the form would silently overwrite a good calibration with
// the defaults.
//
// Once only, and never while a field is focused, so this cannot fight
// someone mid-edit.
let settingsRestored = false;
function restoreSavedSettings(status) {
  if (settingsRestored || !status.playarea || !status.playarea.calibrated) return;
  const set = (id, v) => {
    const el = document.getElementById(id);
    if (el && document.activeElement !== el && v !== undefined && v !== null) {
      el.value = v;
    }
  };
  set("areaWidthMm", status.playarea.width_mm);
  set("areaHeightMm", status.playarea.height_mm);
  set("pxPerMm", status.playarea.px_per_mm);
  settingsRestored = true;
  updateScaleHint();
}

async function refreshStatus() {
  try {
    const status = await api("/api/calibration/status");
    restoreSavedSettings(status);
    setBadge("lensBadge", status.lens.calibrated, status.lens.calibrated ? `RMS ${status.lens.rms_error.toFixed(2)}px` : "not calibrated");
    setBadge("playareaBadge", status.playarea.calibrated,
      status.playarea.calibrated ? `${status.playarea.coverage_cm[0].toFixed(0)}x${status.playarea.coverage_cm[1].toFixed(0)}cm` : "not calibrated");
    // Show the orientation the saved calibration ACTUALLY has, rather
    // than leaving the checkbox on its markup default. A calibration
    // saved before the flag existed reads as unflipped, and that needs
    // to be visible rather than guessed at.
    if (status.playarea.calibrated
        && typeof status.playarea.flip_180 === "boolean"
        && document.activeElement !== flip180Toggle) {
      flip180Toggle.checked = status.playarea.flip_180;
    }
    setBadge("detectorBadge", status.detector.calibrated,
      status.detector.calibrated
        ? `peak ${status.detector.min_peak.toFixed(3)} / margin ${status.detector.min_margin.toFixed(3)}`
        : "using defaults");
  } catch (e) { /* calibration status requires auth; ignore transient failures */ }
}

function setBadge(id, ok, text) {
  const el = document.getElementById(id);
  el.textContent = text;
  el.className = "badge" + (ok ? " ok" : "");
}

// ---- motion tracking -------------------------------------------------
// Server-owned, not a local preference: it changes how the tracker
// associates detections, so it is read back from the server rather than
// assumed from the checkbox's markup.
const motionTrackToggle = document.getElementById("motionTrackToggle");
const motionTrackResult = document.getElementById("motionTrackResult");

function describeMotionTrack(on) {
  if (!motionTrackResult) return;
  motionTrackResult.textContent = on
    ? "On -- a moving token keeps reporting while its code is unreadable."
    : "Off -- a moving token stops reporting until its code decodes again.";
}

if (motionTrackToggle) {
  motionTrackToggle.addEventListener("change", async () => {
    const want = motionTrackToggle.checked;
    motionTrackResult.textContent = "Applying...";
    try {
      const r = await api("/api/tracking", {
        method: "POST",
        body: JSON.stringify({ motion_track: want }),
      });
      motionTrackToggle.checked = r.motion_track;
      describeMotionTrack(r.motion_track);
    } catch (e) {
      // Put the box back where the server actually is, rather than
      // leaving it showing a change that did not happen.
      motionTrackToggle.checked = !want;
      motionTrackResult.textContent = `Failed: ${e.message}`;
    }
  });
}

async function refreshTokens() {
  try {
    const data = await fetch("/api/tokens").then((r) => r.json());
    // Reflect the server's actual setting, so a reload cannot leave the
    // checkbox showing the markup's default while the tracker runs the
    // opposite. Skipped while the box has focus, so it cannot fight a
    // click that is still in flight.
    if (motionTrackToggle && typeof data.motion_track === "boolean"
        && document.activeElement !== motionTrackToggle) {
      motionTrackToggle.checked = data.motion_track;
      if (!motionTrackResult.textContent
          || motionTrackResult.textContent.startsWith("On")
          || motionTrackResult.textContent.startsWith("Off")) {
        describeMotionTrack(data.motion_track);
      }
    }
    const tbody = document.querySelector("#tokenTable tbody");
    tbody.innerHTML = "";
    for (const t of data.tokens) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${t.marker_id}</td><td>${t.name || ""}</td>` +
        `<td>${t.x_mm.toFixed(0)}, ${t.y_mm.toFixed(0)}</td><td>${t.age_s.toFixed(1)}</td>`;
      tbody.appendChild(tr);
    }
    // Mark which markers the camera can see right now, so naming is not
    // guesswork about which disc is which: put one on the table, see
    // which row lights up, name that row.
    const live = new Set(data.tokens.map((t) => String(t.marker_id)));
    for (let id = 0; id < nameCount; id++) {
      const el = document.getElementById(`nameSeen${id}`);
      if (!el) continue;
      const seen = live.has(String(id));
      el.textContent = seen ? "on table" : "not seen";
      el.classList.toggle("live", seen);
    }
    document.getElementById("globalStatus").textContent =
      data.connected ? `connected, ${data.fps.toFixed(0)}fps, ${data.tokens.length} tokens` : "camera disconnected";
  } catch (e) {
    document.getElementById("globalStatus").textContent = "tracker unreachable";
  }
}

document.getElementById("manifestUrl").textContent =
  window.location.origin + "/extension/manifest.json";

refreshStatus();
refreshTokens();
loadNames();
setInterval(refreshStatus, 5000);
setInterval(refreshTokens, 1000);


// ---- preview view switcher -------------------------------------------
const viewRectBtn = document.getElementById("viewRectBtn");
const viewRawBtn = document.getElementById("viewRawBtn");
const overlayToggle = document.getElementById("overlayToggle");
const viewHint = document.getElementById("viewHint");

function setView(v) {
  previewView = v;
  viewRectBtn.classList.toggle("active", v === "rect");
  viewRawBtn.classList.toggle("active", v === "raw");
  // Corner picking is only meaningful on the raw view, so say so rather
  // than letting someone click four corners on the wrong image and get a
  // crop that silently means something else.
  viewHint.textContent = v === "raw"
    ? "Full camera view. Click the 4 play-area corners here (top-left, top-right, bottom-right, bottom-left)."
    : "Rectified view -- this is the image the tracker actually reads. Switch to full camera view to set the play area.";
  if (preview.getAttribute("src")) startFeed();
}
viewRectBtn.addEventListener("click", () => setView("rect"));
viewRawBtn.addEventListener("click", () => setView("raw"));
overlayToggle.addEventListener("change", () => {
  previewOverlay = overlayToggle.checked;
  if (preview.getAttribute("src")) startFeed();
});
setView("rect");

// ---- troubleshooting line --------------------------------------------
// The access log shows only a stream of 200s; when the question is "why
// is this slow" or "why is that token not showing", the useful numbers
// are per-stage timings and per-token state, so surface them directly.
const diagLine = document.getElementById("diagLine");
async function refreshDiag() {
  try {
    const t = await api("/api/tokens");
    if (t.preview_src) previewSrc = t.preview_src;
    const ms = t.timing_ms || {};
    // Every stage, in pipeline order, INCLUDING the pre-pipeline ones.
    // Showing only detect/decode/track once made a deployed server look
    // like it was spending 72ms/frame while actually managing 4.4fps --
    // 155ms/frame was simply not being counted.
    const stages = ["t_gray", "t_rectify", "t_detect", "t_decode",
                    "t_track", "t_preview", "t_total"]
      .filter((k) => ms[k] !== undefined)
      .map((k) => `${k.slice(2)} ${ms[k].toFixed(1)}ms`)
      .join("  ");
    const toks = (t.tokens || [])
      .map((k) => `${k.marker_id}${k.coasting ? "(hold)" : ""}`)
      .join(" ");
    diagLine.textContent =
      `${t.connected ? "connected" : "NOT CONNECTED"}  ` +
      `${(t.fps || 0).toFixed(1)}fps processed  frames ${t.frames || 0}  ` +
      `reconnects ${t.reconnects || 0}\n` +
      `${stages}${stages ? "  " : ""}tokens: ${toks || "none"}` +
      (t.error ? `\nerror: ${t.error}` : "");
  } catch (e) { /* auth prompt / transient */ }
}
setInterval(refreshDiag, 1000);
refreshDiag();
