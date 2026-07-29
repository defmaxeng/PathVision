// ---------- config ----------
const CAPTURE_INTERVAL_MS = 250; // ~4fps, per display_plan.md 1.4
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

// Forward-guidance chevron trail (Forza-style), placed by INVERSE PERSPECTIVE so
// the carets look painted flat on the road. On a flat ground plane the image row
// of a point at forward world-depth Z is y = y_horizon + C/Z, so we lay chevrons
// at *equal world-depth* steps and project them back: size taper, vertical
// compression, and increasing density toward the horizon all fall out for free.
// See why-architecture.md ("Ground-plane chevron trail").
const CHEVRON_WORLD_STEP = 1.0; // world-depth gap between chevrons; larger => more spaced out
const CHEVRON_MAX = 14; // safety cap on how many carets we draw
const CHEVRON_HALF_NEAR_FRAC = 0.08; // nearest caret half-span as a fraction of overlay width; far ones shrink as 1/Z
const CHEVRON_DEPTH_WORLD = 0.6; // apex sits this much farther in depth than its arms (caret "length")
const CHEVRON_ALPHA_MIN = 0.06; // floor only so the faintest caret still renders a pixel
const HORIZON_FALLBACK_FRAC = 0.12; // if the VP estimate fails, horizon = detection-top - this*H
const CHEVRON_COLOR = "64,214,245"; // cyan, matches the reference design
// Merge trail: the same chevrons, but the centerline slides from the ego lane
// (near/bottom) to the right-neighbor lane (far/up). t=1 is near, t=0 is far, so
// the blend runs 0 at/above MERGE_T_START down to 1 at/below MERGE_T_END.
const MERGE_T_START = 0.85; // start easing toward the right lane just above the car
const MERGE_T_END = 0.35; // fully in the right lane by here and beyond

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
    if (lastData) drawOverlay(lastData);
  });
}

// ---------- exit / merge guidance (display_plan.md 1.2) ----------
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
function onPosition({ latitude, longitude }) {
  latestPosition = { latitude, longitude };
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
    if (p) onPosition({ latitude: p[1], longitude: p[0] });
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
    if (lastData) drawOverlay(lastData); // reflect the change on the current frame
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

// ---------- overlay + merge-arrow logic (display_plan.md 1.5) ----------
function drawOverlay(data) {
  lastData = data; // remembered so the toggle button can repaint the current frame
  const { lane_curves, lane_points, infer_width, infer_height } = data;
  overlayCtx.clearRect(0, 0, overlay.width, overlay.height);

  const hasCurves = lane_curves && lane_curves.length > 0;
  const hasPoints = lane_points && lane_points.length > 0;
  if (!hasCurves && !hasPoints) {
    prevSmoothed = null; // drop stale state so a re-detected lane doesn't lurch from an old position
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

  if (renderMode === "dots") {
    if (hasPoints) {
      const scaledPts = lane_points.map((lane) => lane.map(([x, y]) => [x * scaleX, y * scaleY]));
      drawLaneDots(scaledPts);
    }
  } else if (scaled) {
    drawLaneLines(scaled);
  }

  if (!scaled) return; // no curve geometry -> no ego lane / arrow

  const centerX = overlay.width / 2;
  const laneIndices = findEgoLane(scaled, centerX);
  updateHasRightLaneHysteresis(laneIndices !== null && laneIndices.rightNeighborIdx !== null);

  if (isExitPending() && hasRightLaneStable && laneIndices) {
    drawMergeArrow(
      scaled[laneIndices.egoLeftIdx],
      scaled[laneIndices.egoRightIdx],
      scaled[laneIndices.rightNeighborIdx]
    );
  } else if (laneIndices) {
    drawForwardArrow(scaled[laneIndices.egoLeftIdx], scaled[laneIndices.egoRightIdx]);
  }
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
  overlayCtx.strokeStyle = "rgba(255,255,255,0.85)";
  overlayCtx.lineWidth = 3;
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

function laneCenterAt(leftLine, rightLine, fraction) {
  return (xAtFraction(leftLine, fraction) + xAtFraction(rightLine, fraction)) / 2;
}

// [x,y] midpoint between the two ego boundaries at Bezier parameter t -- the
// point the chevron trail sits on. Uses the full (x,y) of each curve so the
// trail follows road curvature and correct vertical placement, not just x.
function laneCenterPointAt(leftLine, rightLine, t) {
  const a = bezierPointAt(leftLine, t);
  const b = bezierPointAt(rightLine, t);
  return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
}

// Intersection of line (a1->a2) with line (b1->b2); null if ~parallel.
function lineIntersect(a1, a2, b1, b2) {
  const dax = a2[0] - a1[0];
  const day = a2[1] - a1[1];
  const dbx = b2[0] - b1[0];
  const dby = b2[1] - b1[1];
  const den = dax * dby - day * dbx;
  if (Math.abs(den) < 1e-6) return null;
  const s = ((b1[0] - a1[0]) * dby - (b1[1] - a1[1]) * dbx) / den;
  return [a1[0] + s * dax, a1[1] + s * day];
}

// Estimate the horizon (vanishing-point row) by intersecting the two ego
// boundaries near their far ends -- mirrors find_vanishing_point in
// lane_detection/visualization/visualize_lanes.py. yFar is the detection-top
// row. Falls back to just above the detection top if the boundaries are
// near-parallel or the intersection is implausible.
function estimateHorizonY(egoLeft, egoRight, yFar) {
  const vp = lineIntersect(
    bezierPointAt(egoLeft, 0), bezierPointAt(egoLeft, 0.2),
    bezierPointAt(egoRight, 0), bezierPointAt(egoRight, 0.2)
  );
  const fallback = yFar - HORIZON_FALLBACK_FRAC * overlay.height;
  if (!vp) return fallback;
  const vy = vp[1];
  // Must sit above the detection top (smaller y) and not off the top of frame.
  if (vy > yFar - 1 || vy < 0.02 * overlay.height) return fallback;
  return vy;
}

// Core inverse-perspective chevron trail along an arbitrary centerline. On a flat
// ground plane the image row of a point at forward world-depth Z is y = yH + C/Z.
// We step Z in equal world increments and project back, so the carets taper,
// compress, and grow denser toward the horizon like markings painted on the road.
// Each caret's apex sits a little farther in depth than its arms, so it points
// up-road and flattens with distance; x is read off `centerAt`, so the trail
// follows whatever path is passed in (straight lane, or a merge into the next).
//   centerAt(t) -> [x, y] overlay px along the guidance path (t=1 near, t=0 far)
//   horizonL/R  -> boundary curves used only to estimate the horizon row
// Caret size is purely a function of inverse-perspective depth (how far the row
// sits below the horizon), NOT the detected lane width -- so a noisy width guess
// can't change the marker size; every caret is the same world-size decal.
function drawChevronTrail(centerAt, horizonL, horizonR) {
  // Sampled centerline y over t in [0,1], to invert t from a target screen row.
  const K = 200;
  const sampT = [];
  const sampY = [];
  for (let k = 0; k <= K; k++) {
    const t = k / K;
    sampT.push(t);
    sampY.push(centerAt(t)[1]);
  }
  const tFromY = (y) => {
    let best = 0;
    let bestD = Infinity;
    for (let k = 0; k < sampY.length; k++) {
      const d = Math.abs(sampY[k] - y);
      if (d < bestD) { bestD = d; best = k; }
    }
    return sampT[best];
  };

  const yNear = centerAt(1)[1]; // near/bottom endpoint
  const yFar = centerAt(0)[1]; // far/top (detection top)
  const yH = estimateHorizonY(horizonL, horizonR, yFar);

  const C = yNear - yH; // depth constant: y(Z) = yH + C/Z with Z(yNear) = 1
  if (!(C > 0) || yFar - yH <= 0) return; // degenerate geometry
  const Zfar = C / (yFar - yH); // world depth at the detection top

  overlayCtx.lineCap = "round";
  overlayCtx.lineJoin = "round";
  for (let i = 0; i < CHEVRON_MAX; i++) {
    const Z = 1 + i * CHEVRON_WORLD_STEP;
    if (Z > Zfar) break;
    const yk = yH + C / Z; // arm row (this chevron's depth)
    const yApex = yH + C / (Z + CHEVRON_DEPTH_WORLD); // apex sits farther up-road

    const tk = tFromY(yk);
    const bx = centerAt(tk)[0];
    const ax = centerAt(tFromY(yApex))[0];
    // Depth scale = 1 at the nearest row, -> 0 at the horizon. This is the image
    // size of a fixed world width under perspective (== 1/Z), so the caret is a
    // constant road decal that shrinks with distance -- no lane-width input.
    const depthScale = (yk - yH) / (yNear - yH);
    const half = CHEVRON_HALF_NEAR_FRAC * overlay.width * depthScale;

    const alpha = Math.max(CHEVRON_ALPHA_MIN, (yk - yH) / (yNear - yH));
    overlayCtx.strokeStyle = `rgba(${CHEVRON_COLOR},${alpha})`;
    overlayCtx.lineWidth = Math.max(1, half * 0.4);
    overlayCtx.beginPath();
    overlayCtx.moveTo(bx + half, yk);
    overlayCtx.lineTo(ax, yApex);
    overlayCtx.lineTo(bx - half, yk);
    overlayCtx.stroke();
  }
}

// Steady-state guidance: chevron trail straight up the ego lane center.
function drawForwardArrow(egoLeft, egoRight) {
  drawChevronTrail((t) => laneCenterPointAt(egoLeft, egoRight, t), egoLeft, egoRight);
}

// Merge guidance: the same chevron trail, but the centerline eases from the ego
// lane (near) over to the right-neighbor lane (far), so the carets lead into the
// exit lane. 0->1 blend as t drops from MERGE_T_START to MERGE_T_END (smoothstep).
function drawMergeArrow(egoLeft, egoRight, rightNeighbor) {
  const blend = (t) => {
    const u = Math.max(0, Math.min(1, (MERGE_T_START - t) / (MERGE_T_START - MERGE_T_END)));
    return u * u * (3 - 2 * u);
  };
  const centerAt = (t) => {
    const ego = laneCenterPointAt(egoLeft, egoRight, t);
    const right = laneCenterPointAt(egoRight, rightNeighbor, t);
    const w = blend(t);
    return [ego[0] + (right[0] - ego[0]) * w, ego[1] + (right[1] - ego[1]) * w];
  };
  drawChevronTrail(centerAt, egoLeft, egoRight);
}

// ---------- boot ----------
(async function main() {
  try {
    setStatus("requesting camera…");
    await startCamera();
    startGps();
    connectWebSocket();
    startCaptureLoop();
    setStatus("running");
  } catch (err) {
    setStatus(`error: ${err.message}`);
    console.error(err);
  }
})();
