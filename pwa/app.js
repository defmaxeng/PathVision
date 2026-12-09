// ---------- config ----------
const CAPTURE_INTERVAL_MS = 250; // ~4 fps: plenty for lane geometry, light on the uplink
// Must match the backend's LANE_INFER_WIDTH/HEIGHT (backend/main.py, default
// 256x144) and the resolution train.py trains at -- capturing at this size
// directly avoids sending bytes the backend just downsamples away.
const CAPTURE_WIDTH = 256;
const CAPTURE_HEIGHT = 144;
const JPEG_QUALITY = 0.7;
const HYSTERESIS_FRAMES = 5; // consecutive frames before flipping has_right_lane
// Temporal smoothing of the per-frame lane curves. Detection is independent per
// frame (no tracking in the model), so control points jitter frame-to-frame; an
// EMA per lane debounces the overlay. SMOOTH_ALPHA is the weight on the previous
// (smoothed) value: 0 = no smoothing, ->1 = frozen. Lanes are matched between
// frames by their bottom control-point x (they're backend-sorted left->right).
const SMOOTH_ALPHA = 0.5;
const SMOOTH_MATCH_PX = 25; // max bottom-x gap (inference px) to treat as the same lane

// Guidance trail: Forza-style chevrons "painted" on the road. Each chevron is
// defined on the ground plane (metres) and projected into the image with a
// flat-road camera model recovered from the ego lane -- see
// lane_detection/visualization/guidance_overlay.py, the Python twin of this code
// (same constants, same geometry, unit-tested). The trail scrolls toward the
// camera at the vehicle's speed, so it moves with the road, not over it.
const LANE_WIDTH_M = 3.7;
const HFOV_DEG = 48; // assumed horizontal field of view of the phone camera
const CHEVRON_WIDTH_M = 1.8;
const CHEVRON_LENGTH_M = 1.5;
const CHEVRON_THICK_M = 0.9;
const CHEVRON_STRIDE_M = 3.8;
const NEAR_FADE_M = 3.5; // trail fades in over this distance past the bottom edge
const TRAIL_FAR_M = 55.0;
const FADE_FAR_START_M = 28.0;
// Lane change: the path's lateral offset eases from the ego-lane centre (0) to
// the next lane's centre (1) between these distances ahead -- it crosses one
// lane marker and only when an exit is pending and a lane exists to the right.
const MERGE_START_M = 6.0;
const MERGE_END_M = 32.0;
const MERGE_SWING_PER_S = 1.6; // how fast the merge swings in/out (fraction per second)
const COLOR_CRUISE = [64, 214, 245]; // cyan
const COLOR_EXIT = [80, 220, 120]; // matches the exit banner green
const FILL_ALPHA = 0.88;
const DEFAULT_SPEED_MPS = 20; // scroll speed when GPS reports no speed
const HORIZON_EMA = 0.7;

// ---------- elements ----------
const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const capture = document.getElementById("capture");
const statusEl = document.getElementById("status");
const toggleBtn = document.getElementById("toggle-render");
const overlayCtx = overlay.getContext("2d");
const captureCtx = capture.getContext("2d");

let latestPosition = null; // most recent GPS fix; exit-detection reads the fix directly in startGps()
let hasRightLaneHistory = [];
let hasRightLaneStable = false;
let prevSmoothed = null; // last frame's smoothed curves (inference coords), for the EMA
let horizonEma = null; // smoothed horizon row (overlay px)
let scene = null; // latest geometry to draw: {scaled, points, laneIndices}
let odometerM = 0; // distance travelled, drives the chevron scroll
let mergeAmount = 0; // 0 = stay in lane, 1 = full lane change (eased)
let speedMps = null; // latest GPS speed, if the device reports one

// Lane render mode: "curves" = fitted quadratic Beziers (product view), "dots" =
// the model's raw decoded per-row points (diagnostic: shows what the Bezier was
// fit to, so a funky curve can be checked against the underlying prediction).
let renderMode = "curves";
let lastData = null; // last frame's payload, so a toggle repaints immediately
if (toggleBtn) {
  toggleBtn.addEventListener("click", () => {
    renderMode = renderMode === "curves" ? "dots" : "curves";
    toggleBtn.textContent = renderMode === "curves" ? "Curves" : "Dots";
    prevSmoothed = null; // don't blend across a mode switch
  });
}

// ---------- exit / merge guidance ----------
// The route (from /route) gives the exit maneuvers with their names + cumulative
// distance. Each GPS fix is turned into "distance travelled along the route", so
// we know the NEXT exit ahead and how far it is. Two thresholds: ANNOUNCE_M shows
// the banner ("which exit"); MERGE_TRIGGER_M (0.2 mi) engages the rightward merge
// chevrons. Manual override forces the merge (demo, phone-at-screen).
const MI_TO_M = 1609.344;
const MERGE_TRIGGER_MI = 0.2; // peel right within 0.2 mi of the exit
const ANNOUNCE_MI = 1.0; // show the exit banner within ~1 mi
const MERGE_TRIGGER_M = MERGE_TRIGGER_MI * MI_TO_M;
const ANNOUNCE_M = ANNOUNCE_MI * MI_TO_M;
const SIM_SPEED_MPS = 28; // ~100 km/h, for the offline GPS simulator

const startInput = document.getElementById("start-input");
const destInput = document.getElementById("dest-input");
const routeBtn = document.getElementById("route-btn");
const exitOverrideBtn = document.getElementById("exit-override");
const simBtn = document.getElementById("sim-btn");
const exitBanner = document.getElementById("exit-banner");

let exitWaypoints = []; // [{lat,lon,distance_m,name,instruction,exit_number}] from /route
let routeGeometry = []; // [[lon,lat],...] route polyline
let routeCumDist = []; // cumulative meters from start to each routeGeometry vertex
let gpsExitPending = false;
let manualExitOverride = false;
let simTimer = null; // non-null while the offline GPS simulator is running

function isExitPending() {
  return manualExitOverride || gpsExitPending;
}

// Great-circle distance in meters between two lat/lon points.
function haversineMeters(lat1, lon1, lat2, lon2) {
  const R = 6371000;
  const toRad = (d) => (d * Math.PI) / 180;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(a));
}

// Cumulative distance (m) from route start to each polyline vertex.
function buildRouteCumDist() {
  routeCumDist = new Array(routeGeometry.length).fill(0);
  for (let i = 1; i < routeGeometry.length; i++) {
    const [lon0, lat0] = routeGeometry[i - 1];
    const [lon1, lat1] = routeGeometry[i];
    routeCumDist[i] = routeCumDist[i - 1] + haversineMeters(lat0, lon0, lat1, lon1);
  }
}

// Distance travelled along the route (m) at the polyline vertex nearest (lat,lon).
// Nearest-vertex is enough given a dense polyline / exact sim positions.
function routeProgressMeters(lat, lon) {
  if (!routeGeometry.length) return null;
  let best = 0;
  let bestD = Infinity;
  for (let i = 0; i < routeGeometry.length; i++) {
    const d = haversineMeters(lat, lon, routeGeometry[i][1], routeGeometry[i][0]);
    if (d < bestD) { bestD = d; best = i; }
  }
  return routeCumDist[best];
}

// [lon,lat] interpolated at cumulative distance s (m) along the route polyline.
function interpolateRoute(s) {
  if (!routeGeometry.length) return null;
  let i = 1;
  while (i < routeCumDist.length && routeCumDist[i] < s) i++;
  if (i >= routeGeometry.length) return routeGeometry[routeGeometry.length - 1];
  const d0 = routeCumDist[i - 1];
  const d1 = routeCumDist[i];
  const f = d1 > d0 ? (s - d0) / (d1 - d0) : 0;
  const [lon0, lat0] = routeGeometry[i - 1];
  const [lon1, lat1] = routeGeometry[i];
  return [lon0 + (lon1 - lon0) * f, lat0 + (lat1 - lat0) * f];
}

function formatDistance(m) {
  const mi = m / MI_TO_M;
  if (mi >= 0.19) return `${mi.toFixed(1)} mi`;
  return `${Math.round(mi * 5280 / 50) * 50} ft`; // nearest 50 ft when close
}

// Human label for an exit: prefer a formal exit number, else the ORS instruction/
// name (US highway ramps often lack a number in OSM data).
function exitLabel(exit) {
  if (exit.exit_number) return `Exit ${exit.exit_number}`;
  const t = (exit.instruction || exit.name || "exit").trim();
  return t.length > 44 ? t.slice(0, 42) + "…" : t;
}

function updateExitBanner(exit, remainingM) {
  if (!exitBanner) return;
  if (!exit || remainingM > ANNOUNCE_M) {
    exitBanner.style.display = "none";
    return;
  }
  exitBanner.style.display = "block";
  exitBanner.textContent = `${exitLabel(exit)} · ${formatDistance(remainingM)}`;
  exitBanner.classList.toggle("pending", remainingM < MERGE_TRIGGER_M);
}

// Single entry point for a GPS fix (real watchPosition OR the simulator): find the
// next exit ahead on the route, announce it, and flip the merge flag at 0.2 mi.
function onPosition({ latitude, longitude, speed }) {
  latestPosition = { latitude, longitude };
  if (typeof speed === "number" && Number.isFinite(speed)) speedMps = speed;
  if (!exitWaypoints.length || !routeGeometry.length) return;
  const s = routeProgressMeters(latitude, longitude);
  if (s === null) return;
  let next = null;
  for (const wp of exitWaypoints) {
    if (wp.distance_m > s + 1) { next = wp; break; } // first exit still ahead
  }
  if (!next) {
    gpsExitPending = false;
    updateExitBanner(null, Infinity);
    return;
  }
  const remaining = next.distance_m - s;
  gpsExitPending = remaining < MERGE_TRIGGER_M;
  updateExitBanner(next, remaining);
}

// POST start+destination to the backend and load the route. `start` is either an
// address string or [lon,lat]. Errors are surfaced loudly (status + console).
async function postRoute(start, destination) {
  setStatus("routing…");
  try {
    const resp = await fetch(`${location.origin}/route`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ start, destination }),
    });
    const data = await resp.json();
    if (data.error) {
      console.warn("route error:", data.error);
      setStatus(`route: ${data.error}`);
      return;
    }
    exitWaypoints = data.exits || [];
    routeGeometry = data.geometry || [];
    buildRouteCumDist();
    const miles = (data.total_distance_m || 0) / MI_TO_M;
    setStatus(`route: ${miles.toFixed(1)} mi, ${exitWaypoints.length} exit(s) — press Simulate`);
  } catch (err) {
    console.error("route failed:", err);
    setStatus(`route failed: ${err.message} (is the backend running?)`);
  }
}

// Route lookup. If a start address is typed, geocode it server-side (no GPS
// needed — works at a desk / over http). Otherwise fall back to device GPS, which
// only works on https or localhost and needs permission.
async function requestRoute() {
  const destination = (destInput?.value || "").trim();
  if (!destination) {
    setStatus("enter a destination first");
    return;
  }
  const startText = (startInput?.value || "").trim();
  if (startText) {
    await postRoute(startText, destination);
    return;
  }
  if (!("geolocation" in navigator)) {
    setStatus("no device GPS — type a start address");
    return;
  }
  setStatus("locating…");
  navigator.geolocation.getCurrentPosition(
    (pos) => postRoute([pos.coords.longitude, pos.coords.latitude], destination),
    (err) => setStatus(`location error: ${err.message} — type a start address instead`),
    { enableHighAccuracy: true, maximumAge: 2000, timeout: 10000 }
  );
}

// Offline GPS simulator: replay synthetic positions along the route polyline at a
// constant speed through onPosition() -- the same path real GPS uses -- so the
// exit banner + merge can be verified with no driving. Real fixes no-op meanwhile.
function stopSimulation() {
  if (simTimer) { clearInterval(simTimer); simTimer = null; }
  if (simBtn) { simBtn.textContent = "Simulate"; simBtn.classList.remove("active"); }
}
function startSimulation() {
  if (!routeGeometry.length) { setStatus("load a route first"); return; }
  if (simTimer) { stopSimulation(); return; }
  const total = routeCumDist[routeCumDist.length - 1] || 0;
  const stepMs = 200;
  const stepM = (SIM_SPEED_MPS * stepMs) / 1000;
  let s = 0;
  simBtn.textContent = "Stop sim";
  simBtn.classList.add("active");
  setStatus("simulating drive…");
  simTimer = setInterval(() => {
    s += stepM;
    if (s >= total) { stopSimulation(); setStatus("sim complete"); return; }
    const p = interpolateRoute(s);
    if (p) onPosition({ latitude: p[1], longitude: p[0], speed: SIM_SPEED_MPS });
  }, stepMs);
}

if (routeBtn) routeBtn.addEventListener("click", requestRoute);
if (destInput) {
  destInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") requestRoute();
  });
}
if (exitOverrideBtn) {
  exitOverrideBtn.addEventListener("click", () => {
    manualExitOverride = !manualExitOverride;
    exitOverrideBtn.textContent = manualExitOverride ? "Exit ON" : "Force Exit";
    exitOverrideBtn.classList.toggle("active", manualExitOverride);
  });
}
if (simBtn) simBtn.addEventListener("click", startSimulation);

function setStatus(text) {
  statusEl.textContent = text;
}

// ---------- service worker ----------
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("service-worker.js").catch((err) => {
    console.warn("Service worker registration failed:", err);
  });
}

// ---------- camera ----------
async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: "environment" },
    audio: false,
  });
  video.srcObject = stream;
  await new Promise((resolve) => (video.onloadedmetadata = resolve));
  resizeCanvases();
}

function resizeCanvases() {
  overlay.width = overlay.clientWidth;
  overlay.height = overlay.clientHeight;
  capture.width = CAPTURE_WIDTH;
  capture.height = CAPTURE_HEIGHT;
}
window.addEventListener("resize", resizeCanvases);

// ---------- GPS ----------
function startGps() {
  if (!("geolocation" in navigator)) return;
  navigator.geolocation.watchPosition(
    (pos) => {
      if (simTimer) return; // simulator is driving onPosition; ignore real fixes
      onPosition(pos.coords);
    },
    (err) => console.warn("Geolocation error:", err),
    { enableHighAccuracy: true, maximumAge: 2000, timeout: 10000 }
  );
}

// ---------- WebSocket (with reconnect) ----------
let ws = null;
function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws/frame`);

  ws.onopen = () => setStatus("connected");
  ws.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      if (data.error) {
        setStatus(`server: ${data.error}`);
        return;
      }
      drawOverlay(data);
    } catch (err) {
      console.warn("Bad message from server:", err);
    }
  };
  ws.onclose = () => {
    setStatus("disconnected, retrying…");
    setTimeout(connectWebSocket, 1000);
  };
  ws.onerror = () => ws.close();
}

// ---------- capture loop ----------
function startCaptureLoop() {
  setInterval(() => {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    captureCtx.drawImage(video, 0, 0, capture.width, capture.height);
    capture.toBlob(
      (blob) => {
        if (blob && ws.readyState === WebSocket.OPEN) ws.send(blob);
      },
      "image/jpeg",
      JPEG_QUALITY
    );
  }, CAPTURE_INTERVAL_MS);
}

// ---------- overlay ----------
// drawOverlay() runs once per inference result (~4 fps): it smooths the lanes and
// works out the ego lane. renderLoop() runs every display frame (60 fps): it
// draws that geometry and advances the chevron scroll, so the trail glides
// smoothly even though detections arrive in steps.
function drawOverlay(data) {
  lastData = data; // remembered so the toggle button can repaint the current frame
  const { lane_curves, lane_points, infer_width, infer_height } = data;

  const hasCurves = lane_curves && lane_curves.length > 0;
  const hasPoints = lane_points && lane_points.length > 0;
  if (!hasCurves && !hasPoints) {
    prevSmoothed = null; // drop stale state so a re-detected lane doesn't lurch from an old position
    horizonEma = null;
    scene = null;
    return;
  }

  const scaleX = overlay.width / infer_width;
  const scaleY = overlay.height / infer_height;

  // Curves drive the smoothing + ego-lane/arrow logic; compute them whenever
  // available so guidance still shows in dots mode. Each curve is 3 quadratic-
  // Bezier control points [x,y] in inference coordinates.
  let scaled = null;
  if (hasCurves) {
    const smoothed = smoothCurves(lane_curves);
    scaled = smoothed.map((ctrl) => ctrl.map(([x, y]) => [x * scaleX, y * scaleY]));
  } else {
    prevSmoothed = null;
  }
  const points = hasPoints
    ? lane_points.map((lane) => lane.map(([x, y]) => [x * scaleX, y * scaleY]))
    : null;

  let laneIndices = null;
  if (scaled) {
    laneIndices = findEgoLane(scaled, overlay.width / 2);
    updateHasRightLaneHysteresis(laneIndices !== null && laneIndices.rightNeighborIdx !== null);
  }
  scene = { scaled, points, laneIndices };
}

let lastFrameTs = null;
function renderLoop(ts) {
  const dt = lastFrameTs === null ? 0 : Math.min(0.1, (ts - lastFrameTs) / 1000);
  lastFrameTs = ts;
  odometerM += (speedMps ?? DEFAULT_SPEED_MPS) * dt;
  const wantMerge = isExitPending() && hasRightLaneStable ? 1 : 0;
  const step = MERGE_SWING_PER_S * dt;
  mergeAmount += Math.max(-step, Math.min(step, wantMerge - mergeAmount));

  overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
  if (scene) {
    const { scaled, points, laneIndices } = scene;
    if (renderMode === "dots") {
      if (points) drawLaneDots(points);
    } else if (scaled && laneIndices) {
      // Curves mode shows only the boundaries the guidance uses (ego lane +
      // right neighbour); dots mode is the unfiltered diagnostic view.
      const { egoLeftIdx, egoRightIdx, rightNeighborIdx } = laneIndices;
      const used = [egoLeftIdx, egoRightIdx, rightNeighborIdx].filter((i) => i !== null);
      drawLaneLines(used.map((i) => scaled[i]));
    }
    if (scaled && laneIndices) {
      const nb = laneIndices.rightNeighborIdx;
      drawGuidanceTrail(
        scaled[laneIndices.egoLeftIdx],
        scaled[laneIndices.egoRightIdx],
        nb !== null ? scaled[nb] : null
      );
    }
  }
  requestAnimationFrame(renderLoop);
}

// Raw per-row model points (diagnostic view). Each lane is a list of [x,y] in
// overlay pixels; drawn as plain dots, no smoothing, so the model's direct
// output is visible warts and all.
function drawLaneDots(lanes) {
  overlayCtx.fillStyle = "rgba(255,80,80,0.9)";
  for (const lane of lanes) {
    for (const [x, y] of lane) {
      overlayCtx.beginPath();
      overlayCtx.arc(x, y, 3, 0, Math.PI * 2);
      overlayCtx.fill();
    }
  }
}

// EMA-smooth this frame's lane curves against the previous frame's, matching
// lanes by their bottom control-point x. Curves are in inference coordinates
// (matched before scaling so SMOOTH_MATCH_PX is resolution-independent). A lane
// with no nearby match last frame (newly appeared) passes through unsmoothed.
function smoothCurves(curves) {
  if (!prevSmoothed) {
    prevSmoothed = curves.map((c) => c.map((p) => p.slice()));
    return prevSmoothed;
  }
  const out = curves.map((c) => {
    const bottomX = c[c.length - 1][0];
    let best = null;
    let bestDist = SMOOTH_MATCH_PX;
    for (const prev of prevSmoothed) {
      const d = Math.abs(prev[prev.length - 1][0] - bottomX);
      if (d < bestDist) {
        bestDist = d;
        best = prev;
      }
    }
    if (!best || best.length !== c.length) return c.map((p) => p.slice());
    return c.map((pt, i) => [
      SMOOTH_ALPHA * best[i][0] + (1 - SMOOTH_ALPHA) * pt[0],
      SMOOTH_ALPHA * best[i][1] + (1 - SMOOTH_ALPHA) * pt[1],
    ]);
  });
  prevSmoothed = out.map((c) => c.map((p) => p.slice()));
  return out;
}

function drawLaneLines(curves) {
  overlayCtx.strokeStyle = "rgba(255,255,255,0.5)";
  overlayCtx.lineWidth = 2;
  for (const c of curves) {
    if (c.length < 3) continue;
    overlayCtx.beginPath();
    overlayCtx.moveTo(c[0][0], c[0][1]);
    overlayCtx.quadraticCurveTo(c[1][0], c[1][1], c[2][0], c[2][1]);
    overlayCtx.stroke();
  }
}

// Point [x,y] on a quadratic Bezier at parameter t in [0,1]. The fit is
// y-parameterized, so t maps ~linearly to image row: t=0 is the top (far)
// endpoint, t=1 the bottom (near) endpoint.
function bezierPointAt(ctrl, t) {
  const u = 1 - t;
  const b0 = u * u;
  const b1 = 2 * u * t;
  const b2 = t * t;
  const x = b0 * ctrl[0][0] + b1 * ctrl[1][0] + b2 * ctrl[2][0];
  const y = b0 * ctrl[0][1] + b1 * ctrl[1][1] + b2 * ctrl[2][1];
  return [x, y];
}

// x value of a curve at a given fraction from top to bottom (t == fraction).
function xAtFraction(curve, fraction) {
  return bezierPointAt(curve, fraction)[0];
}

// Finds the two boundary lines straddling centerX ("ego lane") near the bottom
// of the frame, and whether another line exists further right (has_right_lane).
function findEgoLane(lines, centerX) {
  const nearBottom = 0.9;
  const xs = lines.map((line) => xAtFraction(line, nearBottom));

  let egoLeftIdx = null;
  for (let i = 0; i < xs.length - 1; i++) {
    if (xs[i] <= centerX && xs[i + 1] >= centerX) {
      egoLeftIdx = i;
      break;
    }
  }
  if (egoLeftIdx === null) return null;

  const egoRightIdx = egoLeftIdx + 1;
  const rightNeighborIdx = egoRightIdx + 1 < lines.length ? egoRightIdx + 1 : null;
  return { egoLeftIdx, egoRightIdx, rightNeighborIdx };
}

function updateHasRightLaneHysteresis(rawValue) {
  hasRightLaneHistory.push(rawValue);
  if (hasRightLaneHistory.length > HYSTERESIS_FRAMES) hasRightLaneHistory.shift();
  if (hasRightLaneHistory.length === HYSTERESIS_FRAMES && hasRightLaneHistory.every((v) => v === rawValue)) {
    hasRightLaneStable = rawValue;
  }
}

// ---------- ground-plane guidance trail ----------
// A lane boundary as a function x(y), sampled from its Bezier (sorted by y).
function makeLaneCurve(ctrl) {
  const n = 64;
  const pts = [];
  for (let i = 0; i < n; i++) pts.push(bezierPointAt(ctrl, i / (n - 1)));
  pts.sort((p, q) => p[1] - q[1]);
  const ys = pts.map((p) => p[1]);
  const xs = pts.map((p) => p[0]);
  const k = Math.max(4, Math.floor(n / 12));
  const loSlope = (xs[k] - xs[0]) / Math.max(ys[k] - ys[0], 1e-6);
  const hiSlope = (xs[n - 1] - xs[n - 1 - k]) / Math.max(ys[n - 1] - ys[n - 1 - k], 1e-6);
  return {
    yTop: ys[0],
    yBottom: ys[n - 1],
    xAt(y) {
      if (y <= ys[0]) return xs[0] + (y - ys[0]) * loSlope;
      if (y >= ys[n - 1]) return xs[n - 1] + (y - ys[n - 1]) * hiSlope;
      let lo = 0;
      let hi = n - 1;
      while (hi - lo > 1) {
        const mid = (lo + hi) >> 1;
        if (ys[mid] <= y) lo = mid; else hi = mid;
      }
      const f = (y - ys[lo]) / Math.max(ys[hi] - ys[lo], 1e-9);
      return xs[lo] + (xs[hi] - xs[lo]) * f;
    },
  };
}

// Intersection of line (a1->a2) with line (b1->b2); null if ~parallel.
function lineIntersect(a1, a2, b1, b2) {
  const dax = a2[0] - a1[0];
  const day = a2[1] - a1[1];
  const dbx = b2[0] - b1[0];
  const dby = b2[1] - b1[1];
  const den = dax * dby - day * dbx;
  if (Math.abs(den) < 1e-9) return null;
  const s = ((b1[0] - a1[0]) * dby - (b1[1] - a1[1]) * dbx) / den;
  return [a1[0] + s * dax, a1[1] + s * day];
}

// Horizon row = vanishing point of the far ends of the two ego boundaries.
function estimateHorizonY(left, right) {
  const H = overlay.height;
  const yTop = Math.max(left.yTop, right.yTop);
  const yMid = yTop + 0.25 * (Math.min(left.yBottom, right.yBottom) - yTop);
  const vp = lineIntersect(
    [left.xAt(yTop), yTop], [left.xAt(yMid), yMid],
    [right.xAt(yTop), yTop], [right.xAt(yMid), yMid]
  );
  if (!vp || !(vp[1] > 0.05 * H && vp[1] < yTop - 1)) return yTop - 0.06 * H;
  return vp[1];
}

// Flat-road camera model from the ego lane: image row y = yH + K/D for a point
// D metres ahead, and lane width in px = a * (y - yH). Returns null if the lane
// geometry is degenerate.
function buildGroundModel(left, right, rightNb) {
  const W = overlay.width;
  const rawH = estimateHorizonY(left, right);
  horizonEma = horizonEma === null ? rawH : HORIZON_EMA * horizonEma + (1 - HORIZON_EMA) * rawH;
  const yH = horizonEma;
  const y0 = Math.max(left.yTop, right.yTop);
  const y1 = Math.min(left.yBottom, right.yBottom);
  if (y1 - y0 < 8) return null;
  let num = 0;
  let den = 0;
  for (let i = 0; i < 24; i++) {
    const y = y0 + ((y1 - y0) * i) / 23;
    const w = right.xAt(y) - left.xAt(y);
    const dy = y - yH;
    if (w > 1 && dy > 1) { num += w * dy; den += dy * dy; }
  }
  if (den <= 0 || num <= 0) return null;
  const a = num / den;
  const f = W / 2 / Math.tan((HFOV_DEG * Math.PI) / 360);
  const K = (f * LANE_WIDTH_M) / a;
  const center = (y) => 0.5 * (left.xAt(y) + right.xAt(y));
  const nextCenter = rightNb
    ? (y) => 0.5 * (right.xAt(y) + rightNb.xAt(y))
    : (y) => center(y) + a * (y - yH);
  return {
    yH, K, yDetectTop: y0,
    // Ground point -> image: lateral offset in lanes (1 = next lane's centre), D metres ahead.
    project(lat, D) {
      const y = yH + K / D;
      const c0 = center(y);
      return [c0 + lat * (nextCenter(y) - c0), y];
    },
  };
}

function smoothstep01(u) {
  const v = Math.max(0, Math.min(1, u));
  return v * v * (3 - 2 * v);
}

function mergeOffset(D, amount) {
  return amount * smoothstep01((D - MERGE_START_M) / (MERGE_END_M - MERGE_START_M));
}

// Chevron outline in a local road frame (u metres right, v metres ahead).
const CHEVRON_OUTLINE = (() => {
  const hw = CHEVRON_WIDTH_M / 2;
  const L = CHEVRON_LENGTH_M;
  const t = CHEVRON_THICK_M;
  return [[-hw, 0], [0, L], [hw, 0], [hw, -t], [0, L - t], [-hw, -t]];
})();

function drawGuidanceTrail(egoLeftCtrl, egoRightCtrl, rightNbCtrl) {
  const left = makeLaneCurve(egoLeftCtrl);
  const right = makeLaneCurve(egoRightCtrl);
  const rightNb = rightNbCtrl ? makeLaneCurve(rightNbCtrl) : null;
  const gm = buildGroundModel(left, right, rightNb);
  if (!gm) return;
  // mergeAmount is already gated on hasRightLaneStable (5-frame hysteresis); if
  // this one frame misses the neighbour, project() extrapolates it a lane width over.
  const merge = mergeAmount;

  const dFar = Math.min(TRAIL_FAR_M, (gm.K / Math.max(gm.yDetectTop - gm.yH, 1e-6)) * 1.15);
  // Distance at the bottom edge of the screen: the trail fades in from there,
  // so no half-cut chevron sits at the bottom. Chevrons are anchored to the road
  // at D = k * stride - odometer, so they move only with the vehicle.
  const dBottom = gm.K / Math.max(overlay.height - gm.yH, 1e-6);
  const k0 = Math.ceil((dBottom - CHEVRON_LENGTH_M + odometerM) / CHEVRON_STRIDE_M);
  const polys = [];
  for (let D = k0 * CHEVRON_STRIDE_M - odometerM; D < dFar; D += CHEVRON_STRIDE_M) {
    const s = mergeOffset(D, merge);
    const ds = mergeOffset(D + 0.5, merge) - mergeOffset(D - 0.5, merge);
    const theta = Math.atan2(ds * LANE_WIDTH_M, 1);
    const c = Math.cos(theta);
    const sn = Math.sin(theta);
    const poly = CHEVRON_OUTLINE.map(([u0, v0]) => {
      const u = u0 * c + v0 * sn;
      const v = -u0 * sn + v0 * c;
      return gm.project(s + u / LANE_WIDTH_M, Math.max(D + v, 0.5));
    });
    const nearFade = smoothstep01((D - dBottom) / NEAR_FADE_M);
    const farFade = 1 - smoothstep01((D - FADE_FAR_START_M) / (dFar - FADE_FAR_START_M));
    const alpha = nearFade * farFade;
    if (alpha > 0.01) polys.push([poly, alpha]);
  }

  const col = COLOR_CRUISE.map((v, i) => Math.round(v + (COLOR_EXIT[i] - v) * mergeAmount));
  const rgb = col.join(",");
  overlayCtx.save();
  overlayCtx.lineJoin = "round";
  overlayCtx.shadowColor = `rgba(${rgb},0.65)`;
  overlayCtx.shadowBlur = Math.max(6, overlay.width / 90);
  for (let i = polys.length - 1; i >= 0; i--) { // far -> near
    const [poly, alpha] = polys[i];
    overlayCtx.fillStyle = `rgba(${rgb},${FILL_ALPHA * alpha})`;
    overlayCtx.beginPath();
    overlayCtx.moveTo(poly[0][0], poly[0][1]);
    for (let k = 1; k < poly.length; k++) overlayCtx.lineTo(poly[k][0], poly[k][1]);
    overlayCtx.closePath();
    overlayCtx.fill();
  }
  overlayCtx.restore();
}

// ---------- boot ----------
(async function main() {
  try {
    setStatus("requesting camera…");
    await startCamera();
    startGps();
    connectWebSocket();
    startCaptureLoop();
    requestAnimationFrame(renderLoop);
    setStatus("running");
  } catch (err) {
    setStatus(`error: ${err.message}`);
    console.error(err);
  }
})();
