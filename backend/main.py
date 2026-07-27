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

from lane_detection.training.pytorch_architectures.resnet18 import ResNet18
from lane_detection.visualization.visualize_lanes import Lane_Visual

# Checkpoint produced by lane_detection/training/training_tools/train.py.
MODEL_CHECKPOINT = os.getenv(
    "LANE_MODEL_CHECKPOINT",
    "lane_detection/trained_models/current/weights.pth",
)
# Must match the resolution used when the model was trained.
INFER_WIDTH = int(os.getenv("LANE_INFER_WIDTH", "256"))
INFER_HEIGHT = int(os.getenv("LANE_INFER_HEIGHT", "144"))

app = FastAPI()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ResNet18(4, 48)
model_loaded = False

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

# Same preprocessing used in training (lane_detection/training/training_tools/train.py)
# and in the existing overlay script (lane_detection/visualization/path.py).
preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
])


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model_loaded, "device": str(device)}


def run_inference(frame_bgr: np.ndarray):
    """Decode->resize->infer->postprocess. Runs in a thread so it doesn't block the event loop."""
    frame_bgr = cv2.resize(frame_bgr, (INFER_WIDTH, INFER_HEIGHT))
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor = preprocess(frame_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)  # (1, 4, 48)

    # Lane_Visual already implements the vanishing-point + per-lane-line regression
    # smoothing (see lane_detection/visualization/visualize_lanes.py); reuse its
    # boundary-line output directly instead of re-deriving it here.
    visual = Lane_Visual(output, (INFER_WIDTH, INFER_HEIGHT), frame_bgr)
    lane_points = [
        [[float(x), float(y)] for x, y in marker]
        for marker in visual.markers
    ]
    return lane_points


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

                lane_points = await loop.run_in_executor(None, run_inference, frame)
                await websocket.send_json({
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
