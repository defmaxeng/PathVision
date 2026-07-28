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
const CHEVRON_HALF_K = 0.24; // caret half-span as a fraction of local lane width
const CHEVRON_DEPTH_WORLD = 0.6; // apex sits this much farther in depth than its arms (caret "length")
const CHEVRON_ALPHA_MIN = 0.06; // floor only so the faintest caret still renders a pixel
const HORIZON_FALLBACK_FRAC = 0.12; // if the VP estimate fails, horizon = detection-top - this*H
const CHEVRON_COLOR = "64,214,245"; // cyan, matches the reference design

// ---------- elements ----------
const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const capture = document.getElementById("capture");
const statusEl = document.getElementById("status");
const toggleBtn = document.getElementById("toggle-render");
const overlayCtx = overlay.getContext("2d");
const captureCtx = capture.getContext("2d");

let latestPosition = null; // TODO: wire into backend GPS/exit-detection (display_plan 1.2) once built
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
      latestPosition = pos.coords;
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
  const { lane_curves, lane_points, infer_width, infer_height, exit_pending } = data;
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

  if (exit_pending && hasRightLaneStable && laneIndices) {
    drawMergeArrow(scaled[laneIndices.egoRightIdx], scaled[laneIndices.rightNeighborIdx]);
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

// Forza-style forward guidance: cyan chevrons marching up the ego lane, placed
// by INVERSE PERSPECTIVE. On a flat ground plane the image row of a point at
// forward world-depth Z is y = yH + C/Z. We step Z in equal world increments and
// project back, so the carets taper, compress, and grow denser toward the
// horizon like markings painted on the road. Each caret's apex sits a little
// farther in depth than its arms, so it points up-road and flattens with
// distance; x is always read off the curved centerline, so it leans into turns.
function drawForwardArrow(egoLeft, egoRight) {
  // Sampled centerline y over t in [0,1], to invert t from a target screen row.
  const K = 200;
  const sampT = [];
  const sampY = [];
  for (let k = 0; k <= K; k++) {
    const t = k / K;
    sampT.push(t);
    sampY.push(laneCenterPointAt(egoLeft, egoRight, t)[1]);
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
  // Centerline [x, laneWidth] at parameter t.
  const centerX = (t) => {
    const a = bezierPointAt(egoLeft, t);
    const b = bezierPointAt(egoRight, t);
    return [(a[0] + b[0]) / 2, Math.abs(b[0] - a[0])];
  };

  const yNear = laneCenterPointAt(egoLeft, egoRight, 1)[1]; // near/bottom endpoint
  const yFar = laneCenterPointAt(egoLeft, egoRight, 0)[1]; // far/top (detection top)
  const yH = estimateHorizonY(egoLeft, egoRight, yFar);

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

    const [bx, laneW] = centerX(tFromY(yk));
    const [ax] = centerX(tFromY(yApex));
    const half = CHEVRON_HALF_K * laneW; // pure -> naturally shrinks with depth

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

// "Snakes" from the ego lane's center to the right-neighbor lane's center,
// mirroring Lane_Visual.switch_lanes() in lane_detection/visualization/visualize_lanes.py.
function drawMergeArrow(egoRight, rightNeighbor) {
  const bottomY = overlay.height * 0.9;
  const topY = overlay.height * 0.5;
  const startX = xAtFraction(egoRight, 0.9) - 10; // just left of the ego/right-neighbor boundary
  const endX = xAtFraction(rightNeighbor, 0.5) - 10;
  const midY = (bottomY + topY) / 2;
  const midX = (startX + endX) / 2;

  overlayCtx.strokeStyle = "rgba(80,220,120,0.95)";
  overlayCtx.lineWidth = 5;
  overlayCtx.beginPath();
  overlayCtx.moveTo(startX, bottomY);
  overlayCtx.quadraticCurveTo(midX, midY, endX, topY);
  overlayCtx.stroke();
  drawArrowHead(endX, topY, Math.atan2(topY - midY, endX - midX));
}

function drawArrowHead(x, y, angle) {
  const size = 14;
  overlayCtx.save();
  overlayCtx.translate(x, y);
  overlayCtx.rotate(angle);
  overlayCtx.beginPath();
  overlayCtx.moveTo(0, 0);
  overlayCtx.lineTo(-size, size * 0.6);
  overlayCtx.lineTo(-size, -size * 0.6);
  overlayCtx.closePath();
  overlayCtx.fillStyle = "rgba(80,220,120,0.95)";
  overlayCtx.fill();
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
    setStatus("running");
  } catch (err) {
    setStatus(`error: ${err.message}`);
    console.error(err);
  }
})();
