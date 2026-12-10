# PathVision

[![CI](https://github.com/defmaxeng/PathVision/actions/workflows/ci.yml/badge.svg)](https://github.com/defmaxeng/PathVision/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

Highway lane detection and exit guidance streamed from a PyTorch model to a dashboard-mounted phone PWA.

![PathVision demo: chevron guidance trail that merges right for an upcoming exit](docs/media/demo.gif)

<sub>Held-out TuSimple test clips (unseen during training), selected as the steadiest detections out of 160 random clips with simulated exit distances. White lines show detected lane boundaries; the chevron trail stays in the ego lane until the exit is within 0.2 mi, then shifts one lane right when a right-hand lane is present. Full video: [`docs/media/demo.mp4`](docs/media/demo.mp4).</sub>

## Overview

PathVision splits the work between a phone running an installable web app (PWA) and a backend running inference and routing:

1. **Camera to model:** The phone sends frames over a WebSocket to a **ResNet-18 row-classification detector** trained on TuSimple.
2. **Road-plane projection:** The backend returns smooth quadratic Béziers. The PWA estimates a flat-road camera model from the lane geometry and projects ground-plane chevrons onto the road.
3. **Exit guidance:** Using route data from OpenRouteService, the app tracks distance to the next exit. Within 0.2 mi, it shifts the chevron trail **one lane to the right**, provided a right-hand lane is actually detected.

## Results

| Metric | TuSimple test set (2,782 frames) |
| --- | --- |
| **Accuracy** (official TuSimple metric) | **89.8 %** |
| False positives / false negatives | 0.197 / 0.209 |
| Inference latency (256×144, RTX 4070 Laptop) | **16.7 ms** median, 21.1 ms p95 |
| Camera-pose error (val, random pan/tilt/roll) | 30.2 px vs. 80.7 px without fine-tuning |
| Model size | 93 M parameters, 256×144 RGB input |

Run `python -m lane_detection.eval_tusimple` to reproduce. TuSimple scores a point as accurate within 20 px and a lane as correct if at least 85% of its points pass. Published row-classification models like UFLD reach around 95.9% at 800×288. Here, input resolution stays at 256×144 (~6 KB per uploaded JPEG frame), training uses only the 3,626 labelled TuSimple frames, and output is capped at four lanes (versus up to five in the benchmark). Higher resolution, CULane data, or an auxiliary segmentation loss are straightforward ways to push accuracy higher.

![Validation lane error per epoch](docs/media/training_curves.png)

### Model iterations

| Iteration | Approach | Val lane error |
| --- | --- | --- |
| Regression head (`resnet18.py`) | Global-pooled features → 4×48 x-coordinates with masked MSE | Overfit quickly; forced to predict x on every row even past lane ends |
| **Row classifier** (`resnet18_rowcls.py`) | UFLD-style per-lane, per-row classification over 100 x-bins + an "absent" class, decoded via soft-argmax | 14.1 px |
| **+ peak-local decoding** | Soft-argmax only over ±4 bins around the top bin so ambiguous rows do not average across distant candidate lanes | 86.1 % → 89.3 % TuSimple acc. (no retraining) |
| **+ camera-pose fine-tune** | Random homography (pan/tilt/roll) augmentation for off-axis phone mounts | 14.3 px clean; **80.7 → 30.2 px** warped (`eval_robustness.py --warp`); 89.8 % TuSimple |
| Cascaded Bézier head (`run_training_bezier.py`) | Predicts control points from the row head | No improvement over post-hoc Bézier fitting; not served |

## Guidance overlay

Chevrons are defined as road-surface polygons in metres and projected through a flat-road camera model:

- Forward distance maps to image row via `y = y_h + K / D`, with pixel lane width scaling linearly with `y − y_h`.
- The vanishing point `y_h` comes from the two ego-lane boundaries. Fitting lane width against `y − y_h` using a 3.7 m nominal lane width yields camera height and `K` (`lane_detection/visualization/guidance_overlay.py`).
- Chevron vertices `(lateral, D)` are projected from detected lane centres, foreshortened, curved with the lane, and scrolled toward the camera at vehicle speed so they stay anchored to the road.
- Near an exit, lateral offset eases from `0` (ego lane) to `1` (right lane) between 6 m and 32 m ahead, rotating each chevron along the path heading. The merge only triggers when GPS puts the exit within 0.2 mi **and** a right lane has been detected consistently for 5 frames.

The projection math is implemented in both Python (for demo rendering and tests) and `pwa/app.js` (for the live PWA) using shared constants, and checked against a synthetic pinhole camera in `tests/test_guidance_overlay.py`.

## Architecture

```mermaid
flowchart LR
    subgraph Phone["Phone — installable PWA (pwa/)"]
        CAM["Rear camera<br/>getUserMedia"]
        CAP["Capture loop<br/>~4 fps, 256x144 JPEG"]
        GPS["GPS watchPosition"]
        DEST["Destination input"]
        EXIT["Exit logic<br/>distance to next exit<br/>exit_pending within 0.2 mi"]
        OVL["Overlay (60 fps)<br/>EMA smoothing, ego lane,<br/>ground-plane chevron trail"]
    end

    subgraph Backend["FastAPI backend (backend/)"]
        WS["WebSocket /ws/frame"]
        NET["LaneDetector<br/>ResNet-18 row classifier<br/>per-row x + presence"]
        BEZ["Fit quadratic Béziers"]
        ROUTE["POST /route"]
    end

    subgraph Offline["Offline (lane_detection/, scripts/)"]
        TRAIN["Training on TuSimple<br/>+ homography augmentation"]
        EVAL["TuSimple benchmark<br/>+ demo renderer"]
    end

    ORS["OpenRouteService<br/>geocode + directions"]

    CAM --> CAP -->|JPEG frame| WS --> NET --> BEZ
    BEZ -->|"JSON: lane_curves + lane_points"| OVL
    GPS --> EXIT -->|exit_pending + speed| OVL
    DEST -->|"start + destination"| ROUTE --> ORS
    ORS -->|"exits + route polyline"| EXIT
    TRAIN -.->|"weights.pth"| NET
    TRAIN -.-> EVAL
```

### Key choices

- **Row classification over direct regression:** Per-row bin distributions plus an "absent" class sharpen localization and naturally handle lanes ending mid-frame.
- **Quadratic Béziers:** Degree-2 curves avoid inflection points, preventing noisy rows from creating artificial S-bends.
- **Offloading inference to the server:** Streaming ~4 fps JPEGs and returning curve parameters keeps phone compute light while the PWA interpolates smoothly at 60 fps between updates.
- **Shared `LaneDetector`:** `lane_detection/inference.py:LaneDetector` powers the backend, benchmark, and demo renderer so evaluation matches production inference.

## Setup and usage

```bash
git clone [https://github.com/defmaxeng/PathVision.git](https://github.com/defmaxeng/PathVision.git)
cd PathVision
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)   # or /whl/cpu
pip install -r requirements-dev.txt
pytest -q                                              # geometry, fitting, metric, routing
```

### Training

```bash
# TuSimple (~21 GB on Kaggle: manideep1108/tusimple)
export PATHVISION_DATA_ROOT=/path/to/tusimple             # contains TUSimple/train_set, TUSimple/test_set

python -m lane_detection.training.preprocess_resize        # merge labels and resize 1280x720 -> 256x144
ROWCLS_FINETUNE=0 python lane_detection/training/run_training_rowcls.py   # base training
python lane_detection/training/run_training_rowcls.py                     # homography fine-tuning
python -m lane_detection.eval_tusimple                     # accuracy and latency eval
```

### Running the app

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` or install the PWA on your phone. Because mobile browsers require HTTPS for camera and GPS access, expose the local server over HTTPS when testing in a car (for example, `cloudflared tunnel --url http://localhost:8000`).

Controls in the PWA:
- **Route:** Fetches upcoming exits for a destination (requires `OPENROUTESERVICE_API_KEY`).
- **Simulate:** Drives the route at 100 km/h to preview exit alerts and lane shifts on a desk.
- **Force Exit:** Triggers a right-lane merge immediately without routing.
- **Curves/Dots:** Switches between fitted Bézier curves and raw row-wise predictions.

### Rendering the demo video

```bash
python scripts/render_demo.py --checkpoint lane_detection/trained_models/rowcls_robust/weights.pth
```

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `LANE_MODEL_CHECKPOINT` | `lane_detection/trained_models/rowcls_robust/weights.pth` | Model weights loaded by the backend |
| `LANE_INFER_WIDTH` / `LANE_INFER_HEIGHT` | `256` / `144` | Input dimensions (must match trained weights) |
| `OPENROUTESERVICE_API_KEY` | *unset* | Enables `/route` exit lookup |
| `PATHVISION_DATA_ROOT` | `datasets/tusimple` | Root directory for the TuSimple dataset |

## Repository layout

```text
backend/                 FastAPI server: inference WebSocket, /route, static PWA hosting
lane_detection/
  inference.py           LaneDetector: frame -> lane Béziers shared across app and eval
  eval_tusimple.py       TuSimple evaluation and latency benchmark
  training/              Model definitions, losses, training scripts, preprocessing
  visualization/         Ground-plane chevron renderer, previews, pose-robustness eval
pwa/                     Installable web app: camera capture, GPS/exit state, 60 fps canvas
scripts/                 Demo video generator and training-curve plotter
gps/                     OpenRouteService prototyping scripts
tests/                   pytest suite (run in CI)
docs/                    Initial build plan and README assets
```

## Known limitations and future work

- **Flat-road geometry:** Hills and crests break the planar assumption and cause far-field trail drift.
- **No vehicle occlusion:** Chevrons can draw over cars ahead; masking or truncating at detected vehicles is needed.
- **Single-lane right merges only:** Multi-lane exit maneuvering is outlined in [`docs/build-plan.md`](docs/build-plan.md) but not built.
- **Client-server latency:** Moving inference to ONNX Runtime Web would let the phone run detection locally without a backend round trip.

## License

[MIT](LICENSE)
