// ---------- config ----------
const CAPTURE_INTERVAL_MS = 250; // ~4fps, per display_plan.md 1.4
// Must match the backend's LANE_INFER_WIDTH/HEIGHT (backend/main.py, default
// 256x144) and the resolution train.py trains at -- capturing at this size
// directly avoids sending bytes the backend just downsamples away.
const CAPTURE_WIDTH = 256;
const CAPTURE_HEIGHT = 144;
const JPEG_QUALITY = 0.7;
const HYSTERESIS_FRAMES = 5; // consecutive frames before flipping has_right_lane

// ---------- elements ----------
const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const capture = document.getElementById("capture");
const statusEl = document.getElementById("status");
const overlayCtx = overlay.getContext("2d");
const captureCtx = capture.getContext("2d");

let latestPosition = null; // TODO: wire into backend GPS/exit-detection (display_plan 1.2) once built
let hasRightLaneHistory = [];
let hasRightLaneStable = false;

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
function drawOverlay({ lane_curves, infer_width, infer_height, exit_pending }) {
  overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
  if (!lane_curves || lane_curves.length === 0) return;

  const scaleX = overlay.width / infer_width;
  const scaleY = overlay.height / infer_height;
  // Each curve is 3 quadratic-Bezier control points [x,y] in inference coordinates.
  const scaled = lane_curves.map((ctrl) =>
    ctrl.map(([x, y]) => [x * scaleX, y * scaleY])
  );

  drawLaneLines(scaled);

  const centerX = overlay.width / 2;
  const laneIndices = findEgoLane(scaled, centerX);
  updateHasRightLaneHysteresis(laneIndices !== null && laneIndices.rightNeighborIdx !== null);

  if (exit_pending && hasRightLaneStable && laneIndices) {
    drawMergeArrow(scaled[laneIndices.egoRightIdx], scaled[laneIndices.rightNeighborIdx]);
  } else if (laneIndices) {
    drawForwardArrow(scaled[laneIndices.egoLeftIdx], scaled[laneIndices.egoRightIdx]);
  }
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

function drawForwardArrow(egoLeft, egoRight) {
  const bottomY = overlay.height * 0.9;
  const topY = overlay.height * 0.5;
  const x = laneCenterAt(egoLeft, egoRight, 0.9);
  drawArrowPath([[x, bottomY], [x, topY]]);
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

function drawArrowPath(points) {
  overlayCtx.strokeStyle = "rgba(80,220,120,0.95)";
  overlayCtx.lineWidth = 5;
  overlayCtx.beginPath();
  overlayCtx.moveTo(points[0][0], points[0][1]);
  for (const [x, y] of points.slice(1)) overlayCtx.lineTo(x, y);
  overlayCtx.stroke();
  const [ex, ey] = points[points.length - 1];
  const [px, py] = points[points.length - 2];
  drawArrowHead(ex, ey, Math.atan2(ey - py, ex - px));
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
