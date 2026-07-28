import os
import sys
import asyncio

import cv2
import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lane_detection.training.pytorch_architectures.resnet18_rowcls import ResNet18RowCls
from lane_detection.training.training_tools.bezier_loss import fit_quadratic_beziers_from_rows
from lane_detection.training.training_tools.train import _row_y_norm

# Row-classifier checkpoint produced by run_training_rowcls.py.
MODEL_CHECKPOINT = os.getenv(
    "LANE_MODEL_CHECKPOINT",
    "lane_detection/trained_models/rowcls_robust/weights_last.pth",
)
# Must match the resolution used when the model was trained.
INFER_WIDTH = int(os.getenv("LANE_INFER_WIDTH", "256"))
INFER_HEIGHT = int(os.getenv("LANE_INFER_HEIGHT", "144"))
NUM_LANES = 4
NUM_ROWS = 48

app = FastAPI()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ResNet18RowCls(NUM_LANES, NUM_ROWS, input_hw=(INFER_HEIGHT, INFER_WIDTH))
model_loaded = False

# Normalized row-y grid (y=240..710 over 48 rows), the single source of truth
# shared with training/preview -- used to place the decoded per-row x's before
# fitting the post-hoc cubic Bezier.
Y_NORM = _row_y_norm(NUM_ROWS, "cpu").numpy()

if os.path.exists(MODEL_CHECKPOINT):
    ckpt = torch.load(MODEL_CHECKPOINT, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model_loaded = True
    print(f"[startup] Loaded model checkpoint from {MODEL_CHECKPOINT}")
else:
    print(
        f"[startup] WARNING: no checkpoint found at {MODEL_CHECKPOINT} -- "
        "/ws/frame will reject frames until a trained model is placed there."
    )

model.to(device)
model.eval()

# Same preprocessing used in training (lane_detection/training/training_tools/train.py).
# The ImageNet Normalize MUST match training exactly -- the model was trained on
# normalized inputs, so skipping it here would feed the served model a different
# input distribution and degrade predictions.
preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model_loaded, "device": str(device)}


def run_inference(frame_bgr: np.ndarray):
    """Decode->resize->infer->postprocess. Runs in a thread so it doesn't block the event loop.

    Returns (lane_curves, lane_points), both in inference pixel coordinates:
      - lane_curves: per-lane quadratic-Bezier control points (3 points each),
        sorted left->right -- the smoothed product overlay.
      - lane_points: per-lane raw decoded per-row points ([x,y] for each present
        row), the model's direct output before the Bezier fit. The PWA can toggle
        to these to inspect lanes whose fitted curve looks off."""
    frame_bgr = cv2.resize(frame_bgr, (INFER_WIDTH, INFER_HEIGHT))
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor = preprocess(frame_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(tensor)                                  # dict with "row_logits"
        x_norm, present = model.decode(out["row_logits"])    # (1, lanes, rows)

    x_norm = x_norm.squeeze(0).cpu().numpy()                 # (lanes, rows) in [0,1]
    present = present.squeeze(0).cpu().numpy()               # (lanes, rows) bool

    # Raw decoded points: x per present row placed on the fixed Y_NORM grid. This
    # is exactly what the model emits (no fit), so a "funky" Bezier can be compared
    # against the underlying dots. Kept in slot order (rendering only).
    lane_points = []
    for lane_idx in range(x_norm.shape[0]):
        pts = [
            [float(x_norm[lane_idx, r] * INFER_WIDTH), float(Y_NORM[r] * INFER_HEIGHT)]
            for r in range(x_norm.shape[1])
            if present[lane_idx, r]
        ]
        if pts:
            lane_points.append(pts)

    # Post-hoc quadratic Bezier through the decoded points (same fit as the previews).
    # Degree 2 (3 control points) cannot inflect, so lanes render as a single-
    # curvature "C" instead of the cubic fit's spurious "S".
    ctrl = fit_quadratic_beziers_from_rows(x_norm, present, Y_NORM)   # (lanes, 3, 2) normalized

    lane_curves = []
    for lane_ctrl in ctrl:
        if not np.isfinite(lane_ctrl).all():                 # <4 present rows / unfittable
            continue
        pts = [[float(px * INFER_WIDTH), float(py * INFER_HEIGHT)] for px, py in lane_ctrl]
        lane_curves.append(pts)

    # Sort left->right by the bottom control point x (last, near-endpoint), so the
    # frontend's straddle-based ego-lane test is robust to model slot ordering.
    lane_curves.sort(key=lambda c: c[-1][0])
    return lane_curves, lane_points


@app.websocket("/ws/frame")
async def ws_frame(websocket: WebSocket):
    await websocket.accept()
    if not model_loaded:
        await websocket.send_json({"error": "model not loaded"})

    loop = asyncio.get_event_loop()
    try:
        while True:
            data = await websocket.receive_bytes()
            try:
                buf = np.frombuffer(data, dtype=np.uint8)
                frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError("failed to decode frame")

                lane_curves, lane_points = await loop.run_in_executor(None, run_inference, frame)
                await websocket.send_json({
                    "lane_curves": lane_curves,
                    "lane_points": lane_points,
                    "infer_width": INFER_WIDTH,
                    "infer_height": INFER_HEIGHT,
                })
            except Exception as e:
                # Per display_plan.md 1.1: log and skip rather than crashing the connection.
                print(f"[ws_frame] skipping bad frame: {e}")
    except WebSocketDisconnect:
        pass


# Serve the PWA itself so the phone can load everything (page + WebSocket) from
# one host:port -- lets app.js derive the ws:// URL from location.host instead
# of hardcoding a LAN IP. Mounted last so it doesn't shadow the API routes above.
PWA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pwa")
app.mount("/", StaticFiles(directory=PWA_DIR, html=True), name="pwa")
