# PathVision — AR Windshield Navigation Demo Build Plan

## Goal
Build a PWA that runs on an iPhone, captures live camera footage, runs a ResNet-18 lane-detection model (trained on TuSimple) on each frame, and overlays detected lane lines + a merge-guidance arrow on top of the live video feed — like a windshield HUD for highway driving.

Navigation behavior: steady-state driving shows a straight forward arrow. When the route requires taking an upcoming exit, the arrow "snakes" from the center of the current lane to the center of the lane to its right, repeating each time another right-neighbor lane is detected, until no lane remains to the right (or the exit is reached).

**Out of scope:** suburban roads, intersections, and traffic light detection/turns. This is a highway-only demo — TuSimple-style structured lane markings with a right-side exit ramp, nothing else.

Two build phases:
1. **Phase 1 (required):** Server-side inference. iPhone streams frames to a Python backend running the existing PyTorch model over WebSocket, backend sends back lane coordinates, PWA draws the overlay.
2. **Phase 2 (stretch goal, only after Phase 1 fully works):** Convert the model to ONNX and run inference entirely client-side in-browser via ONNX Runtime Web, eliminating the backend.

Do not skip ahead to Phase 2 until Phase 1 is working end-to-end on a real iPhone over local WiFi.

---

## Phase 1: Server-Side Pipeline

### 1.1 Backend — FastAPI WebSocket server
- Set up a FastAPI app with a WebSocket endpoint (e.g. `/ws/frame`).
- Load the existing trained ResNet-18 lane-detection PyTorch model once at startup (not per-request).
- On each incoming WebSocket message (a JPEG frame as bytes):
  - Decode the JPEG into an image array.
  - Preprocess to match training input exactly (resize, normalize — reuse the exact preprocessing code from training/eval, don't rewrite it from scratch).
  - Run the model forward pass.
  - Postprocess model output into a list of (x, y) pixel coordinates representing the detected lane line(s), in the coordinate space of the original frame.
  - Send back a JSON message: `{"lane_points": [[x,y], ...]}`.
- Add basic error handling: if decode or inference fails on a frame, log it and skip rather than crashing the connection.
- Add a simple `/health` REST endpoint for sanity-checking the server is up.

### 1.2 GPS routing integration — exit detection (backend or client, your call)
- Accept a start point (device GPS) and a destination (user input) once per session.
- Call OpenRouteService once to get the full route, including its turn-by-turn steps (each step has a maneuver type and a distance).
- Since this is highway-only, you don't need bearing/heading math for steady-state driving — the forward arrow just points straight ahead. The only thing GPS needs to tell the client is: **is an exit coming up soon?**
- Track the device's current GPS position locally (via `navigator.geolocation.watchPosition` on the client) and figure out which upcoming step is the exit/ramp maneuver and how far away it is.
- Define an `EXIT_APPROACH_THRESHOLD` (meters, tune by testing). When the remaining distance to the exit step drops below it, set `exit_pending = true`; once the maneuver is passed (or a timeout elapses), set it back to `false`.
- Do NOT call OpenRouteService on every frame — only re-call it if the user has drifted significantly off the original route (e.g. > some threshold distance).
- Send `exit_pending` to the client alongside (or separately from) the lane point data — this is the only navigation signal the overlay needs; everything else (which lane, when to merge) is derived client-side from the vision model's output (see 1.5).

### 1.3 Frontend — PWA shell
- Create a basic installable PWA: `manifest.json`, a service worker (can be minimal — just enough for installability, doesn't need offline caching to be useful for this demo), and an `index.html`/app shell.
- Request camera access via `getUserMedia` (rear-facing camera: `facingMode: 'environment'`), and render the stream into a `<video>` element, full-screen.
- Request GPS permission via `navigator.geolocation`.

### 1.4 Frontend — frame capture loop
- Create a hidden `<canvas>` used only for capturing frames from the `<video>` element.
- On an interval (start at ~250ms, i.e. ~4fps — tune later based on observed latency):
  - Draw the current video frame to the hidden canvas.
  - Export as a JPEG blob (`canvas.toBlob(..., 'image/jpeg', 0.7)` — quality 0.7 is a reasonable starting point to keep payload small).
  - Send the blob over the WebSocket connection to the backend.
- Keep this loop resilient: if a WebSocket send fails or the connection drops, attempt reconnect rather than crashing the capture loop.

### 1.5 Frontend — overlay rendering + merge arrow logic
- Create a second `<canvas>`, absolutely positioned exactly on top of the `<video>` element (same dimensions, same position), with a transparent background.
- On receiving a WebSocket message with `lane_points` (ordered left-to-right) and `exit_pending`:
  - Clear the overlay canvas.
  - Draw the lane line(s) as a path/polygon using the received points.
  - Identify the ego lane: the two adjacent lane lines that straddle the frame's horizontal center.
  - Compute `has_right_lane`: whether another detected lane line exists to the right of the ego lane's right boundary.
  - Apply hysteresis to `has_right_lane` — only flip its value after it's been consistent for N consecutive frames (start with N≈5) so a single occluded/noisy frame doesn't make the arrow flicker.
- Arrow state machine (runs client-side every frame, doesn't need to wait on a new GPS message):
  - **Steady state** (`exit_pending == false`, or `has_right_lane == false`): draw a straight arrow up the center of the ego lane.
  - **Merge state** (`exit_pending == true` and `has_right_lane == true`): draw a curved "snake" arrow from the center of the ego lane to the center of the right-neighbor lane at some look-ahead distance, animating the transition.
  - Once `has_right_lane` reads `false` (no more lanes to the right) or `exit_pending` clears, drop back to steady state.
- Keep the draw loop decoupled from the capture loop — draw whenever new data arrives, don't block on it.

### 1.6 End-to-end test
- Run the backend locally, connect from an iPhone on the same WiFi network (use the local network IP, not localhost).
- Confirm: video renders, frames are being sent, lane overlay appears and roughly tracks visible lane markings, arrow points straight in steady state, and — near a real or simulated exit — snakes toward the right lane when one is detected.
- Note any obvious jitter, lag, or misalignment between overlay and video — don't fix yet, just note it.

### 1.7 Polish pass
- If overlay jitters between frames, consider simple interpolation/smoothing between the last two received point sets rather than jumping instantly.
- Tune the frame capture interval based on observed round-trip latency (check WebSocket send-to-receive time).
- Test outdoors in daylight on an actual road/driveway if possible, since lighting conditions affect lane detection accuracy.

### Phase 1 deliverable
A working demo: point the phone at a road, see lane lines overlaid live on the camera feed in Safari, with a forward arrow in steady state that snakes to the right lane when an exit is coming up. Record a 30–60 second screen capture video of this working.

---

## Phase 2 (Stretch Goal): Client-Side ONNX Inference

Only start this after Phase 1 is fully working and recorded. If time runs out, Phase 1 alone is a complete, honest deliverable — do not claim Phase 2 features that don't work.

### 2.1 Model conversion
- Export the trained PyTorch ResNet-18 model to ONNX format (`torch.onnx.export`).
- Verify the ONNX model produces the same (or near-identical) output as the original PyTorch model on a few test images before proceeding — this is a critical check, don't skip it.

### 2.2 In-browser inference
- Add `onnxruntime-web` to the PWA.
- Load the ONNX model client-side.
- Replace the WebSocket frame-sending logic with local inference: run the captured frame directly through the ONNX model in-browser instead of sending it to the backend.
- Reuse the exact same preprocessing/postprocessing logic as the backend version, ported to JavaScript.
- Keep the overlay-drawing and merge-arrow state machine unchanged — `lane_points` now comes from local inference instead of a WebSocket message. `exit_pending` still needs some channel from the GPS/routing logic (keep it on a lightweight WebSocket or REST poll — it's tiny and infrequent, so it doesn't reintroduce the per-frame backend dependency you just removed).

### 2.3 Benchmark and optimize (only if there's time, and only report what you actually measure)
- Measure inference time per frame in-browser (e.g. `performance.now()` before/after the inference call). Log this — this is your real, defensible number, not a guess.
- If inference is slow, try:
  - Quantizing the model (fp32 → int8) before export, and re-measure.
  - Downsampling input resolution before inference, and re-measure.
- Only write these up as resume bullets if you have real before/after numbers. If quantization doesn't help or you don't get to it, don't write anything about it — no placeholder numbers.

### Phase 2 deliverable
If successful: same demo as Phase 1, but with no backend — fully on-device inference, plus whatever real latency numbers you measured. If partially successful (e.g. conversion works but is too slow to be usable), that's still worth documenting honestly as "explored," not as a shipped feature.

---

## Ground rules throughout
- Do not fabricate accuracy percentages, latency numbers, or "Nx faster" claims. Every number that ends up in a resume bullet must come from an actual measurement taken during this build.
- If something doesn't work (e.g. ONNX conversion fails, or on-device inference is too slow to be usable), that's a valid outcome — report it as "attempted X, found Y" rather than silently dropping it or overstating what was achieved.
- Prioritize a fully working Phase 1 over a partially working Phase 2. A complete, honest, working server-side demo is a stronger deliverable than a broken or unverified client-side one.