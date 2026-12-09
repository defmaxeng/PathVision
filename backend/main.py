import os
import sys
import asyncio
from typing import List, Union

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    import openrouteservice
except ImportError:  # routing is optional; the manual override works without it
    openrouteservice = None

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.routing import extract_exits
from lane_detection.inference import DEFAULT_CHECKPOINT, LaneDetector

# Row-classifier checkpoint produced by run_training_rowcls.py.
MODEL_CHECKPOINT = os.getenv("LANE_MODEL_CHECKPOINT", DEFAULT_CHECKPOINT)
# Must match the resolution used when the model was trained.
INFER_WIDTH = int(os.getenv("LANE_INFER_WIDTH", "256"))
INFER_HEIGHT = int(os.getenv("LANE_INFER_HEIGHT", "144"))

app = FastAPI()

detector = LaneDetector(MODEL_CHECKPOINT, INFER_WIDTH, INFER_HEIGHT)
device = detector.device
model_loaded = detector.loaded
if model_loaded:
    print(f"[startup] Loaded model checkpoint from {MODEL_CHECKPOINT} on {device}")
else:
    print(
        f"[startup] WARNING: no checkpoint found at {MODEL_CHECKPOINT} -- "
        "/ws/frame will reject frames until a trained model is placed there."
    )


# OpenRouteService client for the one-shot route lookup (POST /route). The API key
# stays server-side (never shipped to the PWA); if it's unset, /route returns a
# clean error and the client's manual exit-override still works.
ORS_API_KEY = os.getenv("OPENROUTESERVICE_API_KEY")
ors_client = None
if openrouteservice is not None and ORS_API_KEY:
    ors_client = openrouteservice.Client(key=ORS_API_KEY)
    print("[startup] OpenRouteService client ready")
else:
    print(
        "[startup] NOTE: routing disabled (openrouteservice missing or "
        "OPENROUTESERVICE_API_KEY unset) -- /route will error; manual override still works."
    )

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model_loaded, "device": str(device),
            "routing": ors_client is not None}


class RouteRequest(BaseModel):
    start: Union[str, List[float]]           # address string, or [lon, lat] from GPS
    destination: Union[str, List[float]]     # address string, or [lon, lat]


def _resolve_coords(x):
    """Return [lon, lat] for x that is either already coords or an address string
    to geocode. Returns None if a string can't be geocoded."""
    if not isinstance(x, str):
        return x
    geo = ors_client.pelias_search(text=x)
    features = geo.get("features") or []
    return features[0]["geometry"]["coordinates"] if features else None


@app.post("/route")
def route(req: RouteRequest):
    """One-shot route lookup. Geocodes start/destination when given as address
    strings (so the client works without live GPS), asks ORS for a driving route,
    and returns the exits + polyline. Errors are returned as JSON, never a 500."""
    if ors_client is None:
        return {"error": "routing not configured (OPENROUTESERVICE_API_KEY unset)"}
    try:
        start = _resolve_coords(req.start)
        if start is None:
            return {"error": f"could not geocode start: {req.start!r}"}
        dest = _resolve_coords(req.destination)
        if dest is None:
            return {"error": f"could not geocode destination: {req.destination!r}"}
        route_geojson = ors_client.directions(
            coordinates=[start, dest],
            profile="driving-car",
            format="geojson",
            instructions=True,
        )
        feat = route_geojson["features"][0]
        return {
            "exits": extract_exits(route_geojson),
            "destination": dest,
            # Full polyline ([[lon,lat],...]) so the client can measure route
            # progress and drive the offline GPS simulator along the real route.
            "geometry": feat["geometry"]["coordinates"],
            "total_distance_m": feat["properties"]["summary"]["distance"],
        }
    except Exception as e:
        print(f"[route] failed: {e}")
        return {"error": f"routing failed: {e}"}


def run_inference(frame_bgr: np.ndarray):
    """Decode->resize->infer->postprocess. Runs in a thread so it doesn't block the
    event loop. Returns (lane_curves, lane_points) in inference pixel coordinates;
    see lane_detection/inference.py."""
    return detector(frame_bgr)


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
                # Log and skip rather than crashing the connection.
                print(f"[ws_frame] skipping bad frame: {e}")
    except WebSocketDisconnect:
        pass


# Serve the PWA itself so the phone can load everything (page + WebSocket) from
# one host:port -- lets app.js derive the ws:// URL from location.host instead
# of hardcoding a LAN IP. Mounted last so it doesn't shadow the API routes above.
PWA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pwa")
app.mount("/", StaticFiles(directory=PWA_DIR, html=True), name="pwa")
