# PathVision

> Real-time highway lane detection and exit guidance, streamed from a deep-learning model to a phone in your car.

![Lane detection inference demo](inference_demo_exit.gif)

## Description
PathVision is a full-stack augmented-reality driving assistant that runs in the browser as an installable PWA. It streams your phone's camera to a real-time lane-detection model (a ResNet-18 network trained on TuSimple) and overlays a guidance path directly onto the road ahead — a trail you simply drive along. Using GPS routing, it bends that path toward your upcoming exit, so picking the right lane on a multi-exit highway stops being a guessing game


PathVision runs a ResNet-18 row-classification model that predicts lane positions frame-by-frame, fits smooth quadratic Bézier curves through them, and streams the result over a WebSocket to a mobile PWA. With an optional [OpenRouteService](https://openrouteservice.org/) key it also looks up your route's highway exits and guides you toward the correct off-ramp.

## Features

- **Real-time lane detection** — a ResNet-18 row classifier decodes per-row lane points at inference resolution.
- **Smooth overlays** — decoded points are fit with quadratic Béziers, so lanes render as clean curves instead of jittery dots.
- **Phone-first PWA** — an installable web app mounts the camera and draws the overlay; page and WebSocket are served from a single host.
- **Exit guidance (optional)** — geocodes start/destination and pulls off-ramp maneuvers from OpenRouteService; a manual override works without a key.
- **GPU or CPU** — automatically uses CUDA when available, falls back to CPU otherwise.

## Architecture

```mermaid
flowchart LR
    subgraph Phone["Phone — installable PWA (pwa/)"]
        CAM["Rear camera<br/>getUserMedia"]
        CAP["Capture loop<br/>~4 fps, 256x144 JPEG"]
        GPS["GPS watchPosition"]
        DEST["Destination input"]
        EXIT["Exit logic<br/>distance to next exit<br/>exit_pending within 0.2 mi"]
        OVL["Canvas overlay<br/>EMA smoothing, ego-lane,<br/>inverse-perspective chevron trail"]
    end

    subgraph Backend["FastAPI backend (backend/main.py)"]
        WS["WebSocket /ws/frame"]
        PRE["Preprocess<br/>resize + ImageNet norm"]
        NET["ResNet-18 row classifier<br/>ResNet18RowCls (PyTorch)<br/>per-row x + presence"]
        BEZ["Fit quadratic Béziers"]
        ROUTE["POST /route"]
    end

    subgraph Offline["Offline (lane_detection/)"]
        TRAIN["Training on TuSimple<br/>+ homography augmentation"]
    end

    ORS["OpenRouteService<br/>geocode + directions"]

    CAM --> CAP -->|JPEG frame| WS --> PRE --> NET --> BEZ
    BEZ -->|"JSON: lane_curves + lane_points"| OVL
    GPS --> EXIT -->|exit_pending| OVL
    DEST -->|"start + destination"| ROUTE --> ORS
    ORS -->|"exits + route polyline"| EXIT
    TRAIN -.->|"weights.pth (rowcls_robust)"| NET
```

- `backend/main.py` — FastAPI app: serves the PWA, runs inference over `/ws/frame`, and exposes `/route` and `/health`.
- `lane_detection/` — model architectures, training scripts, trained checkpoints, and visualization tools.
- `pwa/` — the progressive web app (HTML/JS, manifest, service worker).
- `gps/` — OpenRouteService helpers for routes and isochrones.

## Prerequisites

- Python 3.10+
- (Optional) An NVIDIA GPU with CUDA 12.1 for faster inference
- (Optional) An [OpenRouteService API key](https://openrouteservice.org/dev/#/signup) for exit routing

## Installation

```bash
# 1. Clone the repo
git clone https://github.com/defmaxeng/PathVision.git
cd PathVision

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install PyTorch (GPU build shown; omit the index URL for CPU-only)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## Running the app

```bash
# Start the server (serves the PWA and the inference WebSocket)
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Then open **http://localhost:8000** in your browser, or install the PWA on your phone.

To reach the server from your phone over the internet (e.g. in the car), expose it with a tunnel:

```bash
# Windows (PowerShell)
& "$env:USERPROFILE\cloudflared.exe" tunnel --url http://localhost:8000
```

Verify the server and model are up:

```bash
curl http://localhost:8000/health
# {"status":"ok","model_loaded":true,"device":"cuda","routing":false}
```

## Configuration

Set via environment variables (all optional):

| Variable                   | Default                                                     | Description                                  |
| -------------------------- | ---------------------------------------------------------- | -------------------------------------------- |
| `LANE_MODEL_CHECKPOINT`    | `lane_detection/trained_models/rowcls_robust/weights_last.pth` | Path to the trained model checkpoint     |
| `LANE_INFER_WIDTH`         | `256`                                                      | Inference input width (must match training)  |
| `LANE_INFER_HEIGHT`        | `144`                                                      | Inference input height (must match training) |
| `OPENROUTESERVICE_API_KEY` | _unset_                                                    | Enables `/route` exit lookup when set        |

## Training

Training scripts live in `lane_detection/training/`:

```bash
python lane_detection/training/run_training_rowcls.py
```

Checkpoints are written under `lane_detection/trained_models/`.

## Project structure

```
backend/          FastAPI server (inference WebSocket, routing, static PWA)
lane_detection/   Model architectures, training, trained checkpoints, visualization
pwa/              Progressive web app (camera capture + overlay rendering)
gps/              OpenRouteService route/isochrone helpers
requirements.txt  Python dependencies
```

## License

[license]
