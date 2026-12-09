# PathVision

[![CI](https://github.com/defmaxeng/PathVision/actions/workflows/ci.yml/badge.svg)](https://github.com/defmaxeng/PathVision/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

> Real-time highway lane detection and exit guidance, streamed from a deep-learning model to a phone in your car.

![PathVision demo: chevron guidance trail that merges right for an upcoming exit](docs/media/demo.gif)

<sub>Real model output on held-out TuSimple test clips (never seen in training), picked as the clips with the steadiest detections out of 160 random ones. The exit and its distance are simulated. Detected lane boundaries are drawn in white, and the trail follows the ego lane until the exit is within 0.2 mi. Then it swings across exactly one lane marker into the lane on the right. Full quality: [`docs/media/demo.mp4`](docs/media/demo.mp4).</sub>

## What it is

PathVision is an augmented-reality driving assistant that runs as an installable web app (PWA) on a phone mounted on the dashboard:

1. The phone streams its camera to a **ResNet-18 row-classification lane detector** (PyTorch, trained on TuSimple) over a WebSocket.
2. The detected lanes come back as smooth quadratic Béziers. The phone recovers a **flat-road camera model** from them and paints a Forza-style chevron trail onto the road.
3. With a route from OpenRouteService, it tracks the distance to your exit and, within 0.2 mi, bends the trail **into the lane on your right**, but only if the model actually sees a lane there.

## Results

| | TuSimple test set (2,782 frames) |
| --- | --- |
| **Accuracy** (official metric) | **89.8 %** |
| False positives / false negatives | 0.197 / 0.209 |
| Inference latency (256×144, RTX 4070 Laptop) | **16.7 ms** median, 21.1 ms p95 |
| Robustness to camera aim (val, random pan/tilt/roll) | 30.2 px error vs. 80.7 px without the fine-tune |
| Model size | 93 M parameters, single 256×144 RGB frame in |

Reproduce with `python -m lane_detection.eval_tusimple`. The metric is TuSimple's own: a point counts if it is within 20 px, and a lane counts if at least 85% of its points do. Published row-classification models such as UFLD report about 95.9% at 800×288. PathVision gives up some accuracy on purpose: it runs at 256×144 so the phone uploads about 6 KB per frame, trains on the 3,626 labelled TuSimple frames only, and predicts four lanes, while the benchmark scores up to five. Closing that gap (higher input resolution, the CULane data, an auxiliary segmentation loss) is the obvious next step on the model side.

![Validation lane error per epoch](docs/media/training_curves.png)

### How the model got here

| Iteration | Idea | Val lane error |
| --- | --- | --- |
| Regression head (`resnet18.py`) | Global-pooled features → 4×48 x-coordinates, masked MSE | Overfit fast; forced to output an x on every row, even past where a lane ends |
| **Row classifier** (`resnet18_rowcls.py`) | UFLD-style: per lane and row, classify over 100 x-bins plus an "absent" class; soft-argmax for sub-bin x | 14.1 px |
| **+ peak-local decoding** | Average only ±4 bins around the most likely bin, so an ambiguous row isn't averaged onto bare road between two candidate positions | TuSimple accuracy 86.1 % → 89.3 %, no retraining |
| **+ camera-pose fine-tune** | Random homography (pan/tilt/roll) augmentation, so a phone that isn't perfectly centred still works | 14.3 px clean; on warped frames **80.7 → 30.2 px** (`eval_robustness.py --warp`); TuSimple 89.8 % |
| Cascaded Bézier head (`run_training_bezier.py`) | Regress control points from the row head | No gain over fitting a Bézier after the fact, so it isn't served |

## The guidance overlay

The trail is not a sprite stretched over the image. Every chevron is a polygon **on the road surface**, in metres, projected through a camera model:

- On a flat road, an image row maps to forward distance as `y = y_h + K / D`, and lane width in pixels grows linearly with `y − y_h`.
- `y_h` is the vanishing point of the two ego-lane boundaries. A least-squares fit of lane width against `y − y_h`, together with the known 3.7 m lane width, gives the camera height and hence `K` (`lane_detection/visualization/guidance_overlay.py`).
- Each chevron vertex `(lateral, D)` is projected through that model, using the detected lane centres. Chevrons therefore foreshorten, shrink, bend with the lane, and **scroll toward the camera at the vehicle's speed**, so they stay stuck to the asphalt.
- For an exit, the path's lateral offset eases from 0 (ego-lane centre) to 1 (next lane's centre) between 6 m and 32 m ahead, and each chevron rotates to follow the path's heading. The merge engages only when GPS says the exit is within 0.2 mi **and** a right-hand lane has been stable for 5 frames.

The same geometry exists twice, once in Python for the demo renderer and tests and once in `pwa/app.js` for the live app. Both use the same constants, and `tests/test_guidance_overlay.py` checks the math against a synthetic pinhole camera.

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

**Design decisions**

- **Row classification instead of regression.** Predicting a distribution over x-bins per row (plus "no lane here") localises better than one global regression, and it lets a lane simply end.
- **Quadratic, not cubic, Béziers.** Degree 2 can't inflect, so noisy rows never produce a spurious "S"-shaped lane.
- **Server-side inference.** The phone sends 256×144 JPEGs at about 4 fps and receives only curve control points. The overlay animates at display rate in between, so motion stays smooth even though geometry updates in steps.
- **One inference path.** The backend, the benchmark, and the demo renderer all call `lane_detection/inference.py:LaneDetector`, so the published numbers describe the served model.

## Getting started

```bash
git clone https://github.com/defmaxeng/PathVision.git
cd PathVision
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # or /whl/cpu
pip install -r requirements-dev.txt
pytest -q                                              # geometry, fitting, metric, routing
```

### Data and training

```bash
# TuSimple (~21 GB on Kaggle: manideep1108/tusimple). Keep it anywhere:
export PATHVISION_DATA_ROOT=/path/to/tusimple             # contains TUSimple/train_set, TUSimple/test_set

python -m lane_detection.training.preprocess_resize        # one-time: merge labels, 1280x720 -> 256x144
ROWCLS_FINETUNE=0 python lane_detection/training/run_training_rowcls.py   # base model
python lane_detection/training/run_training_rowcls.py                     # camera-pose fine-tune
python -m lane_detection.eval_tusimple                     # benchmark + latency
```

### Run the app

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000**, or install the PWA on your phone. To reach the server from the car, put it behind an HTTPS tunnel such as `cloudflared tunnel --url http://localhost:8000`. Camera and GPS need HTTPS.

- **Route** looks up exits for a destination (needs `OPENROUTESERVICE_API_KEY`).
- **Simulate** drives the route at 100 km/h so you can watch the exit banner and merge without moving.
- **Force Exit** engages the merge immediately, with no routing needed.
- **Curves/Dots** toggles between the fitted Béziers and the raw per-row model output.

### Re-render the demo

```bash
python scripts/render_demo.py --checkpoint lane_detection/trained_models/rowcls_robust/weights.pth
```

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `LANE_MODEL_CHECKPOINT` | `lane_detection/trained_models/rowcls_robust/weights.pth` | Checkpoint the backend serves (best validation epoch) |
| `LANE_INFER_WIDTH` / `LANE_INFER_HEIGHT` | `256` / `144` | Inference resolution (must match training) |
| `OPENROUTESERVICE_API_KEY` | *unset* | Enables `/route` exit lookup |
| `PATHVISION_DATA_ROOT` | `datasets/tusimple` | Where the TuSimple download lives |

## Project structure

```
backend/                 FastAPI server: inference WebSocket, /route, serves the PWA
lane_detection/
  inference.py           LaneDetector: frame -> lane Béziers (shared by everything)
  eval_tusimple.py       Official TuSimple metric + latency benchmark
  training/              Architectures, losses, training loops, preprocessing
  visualization/         Guidance overlay (ground-plane chevrons), previews, robustness eval
pwa/                     Installable web app: camera capture, GPS/exit logic, 60 fps overlay
scripts/                 Demo renderer, training-curve plot
gps/                     OpenRouteService exploration scripts
tests/                   pytest suite (runs in CI)
docs/                    Original build plan, README media
```

## Limitations and next steps

- **Flat-road assumption.** Hills and crests bend the real road away from the model, so the far end of the trail drifts.
- **No occlusion handling.** Chevrons are painted over vehicles ahead. A segmentation mask, or simply stopping the trail at the first detected vehicle, would fix this.
- **Right-hand exits, one lane at a time.** Multi-lane "snaking" toward a far-right exit lane is designed in [`docs/build-plan.md`](docs/build-plan.md) but not built.
- **Server round trip.** The next step is ONNX Runtime Web, which would run the model on the phone and remove the backend entirely.

## License

[MIT](LICENSE)
