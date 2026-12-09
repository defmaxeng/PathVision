"""Official-style TuSimple benchmark evaluation + latency measurement.

Scores a checkpoint on the held-out TuSimple *test* set (2,782 frames the model
never trained on) with the benchmark's own metric:

* a predicted point is correct if it is within 20 px (scaled by the lane's
  angle) of ground truth at that row;
* a lane is matched if >= 85 % of its points are correct;
* Accuracy = mean point accuracy of the best-matching predicted lane per GT lane;
  FP / FN = unmatched predicted / ground-truth lanes.

Predictions are made at 256x144 and scaled back to 1280x720. The model emits
rows y=240..710; rows above 240 are reported as "no lane", which matches what the
live app draws.

    python -m lane_detection.eval_tusimple --data-root C:/path/to/tusimple \
        --checkpoint lane_detection/trained_models/rowcls_robust/weights.pth
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lane_detection.inference import LaneDetector  # noqa: E402

PIXEL_THRESH = 20
PT_THRESH = 0.85


def _lane_angle(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    m = xs >= 0
    if m.sum() > 1:
        k = np.polyfit(ys[m], xs[m], 1)[0]
        return np.arctan(k)
    return 0.0


def _line_accuracy(pred, gt, thresh):
    pred = np.array([p if p >= 0 else -100 for p in pred])
    gt = np.array([g if g >= 0 else -100 for g in gt])
    return np.sum(np.where(np.abs(pred - gt) < thresh, 1.0, 0.0)) / len(gt)


def bench(pred_lanes, gt_lanes, y_samples):
    """TuSimple LaneEval.bench for one image -> (accuracy, fp, fn)."""
    if any(len(p) != len(y_samples) for p in pred_lanes):
        raise ValueError("prediction length mismatch")
    angles = [_lane_angle(x, y_samples) for x in gt_lanes]
    threshs = [PIXEL_THRESH / np.cos(a) for a in angles]
    line_accs, fn, matched = [], 0.0, 0.0
    for gt, thresh in zip(gt_lanes, threshs):
        accs = [_line_accuracy(np.array(p), np.array(gt), thresh) for p in pred_lanes]
        max_acc = max(accs) if accs else 0.0
        if max_acc < PT_THRESH:
            fn += 1
        else:
            matched += 1
        line_accs.append(max_acc)
    fp = len(pred_lanes) - matched
    if len(gt_lanes) > 4 and fn > 0:
        fn -= 1
    s = sum(line_accs)
    if len(gt_lanes) > 4:
        s -= min(line_accs)
    return (s / max(min(4.0, len(gt_lanes)), 1.0),
            fp / len(pred_lanes) if pred_lanes else 0.0,
            fn / max(min(len(gt_lanes), 4.0), 1.0))


def predict_tusimple(detector: LaneDetector, img_bgr, h_samples):
    """Model output resampled onto the label's h_samples (1280x720 pixels)."""
    x_norm, present = detector.decode(img_bgr)
    H, W = img_bgr.shape[:2]
    row_y = detector.y_norm * detector.infer_height * (H / detector.infer_height)
    lanes = []
    for lane in range(x_norm.shape[0]):
        m = present[lane]
        if m.sum() < 2:
            continue
        ys, xs = row_y[m], x_norm[lane][m] * W
        out = []
        for h in h_samples:
            if ys.min() - 1 <= h <= ys.max() + 1:
                out.append(float(np.interp(h, ys, xs)))
            else:
                out.append(-2.0)
        lanes.append(out)
    return lanes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=os.getenv("PATHVISION_DATA_ROOT", "datasets/tusimple"))
    ap.add_argument("--checkpoint", default="lane_detection/trained_models/rowcls_robust/weights.pth")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N frames")
    ap.add_argument("--json", help="write the summary here as JSON")
    args = ap.parse_args()

    root = os.path.join(args.data_root, "TUSimple")
    with open(os.path.join(root, "test_label.json")) as f:
        labels = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        labels = labels[: args.limit]

    det = LaneDetector(args.checkpoint)
    if not det.loaded:
        sys.exit(f"checkpoint not found: {args.checkpoint}")

    acc = fp = fn = 0.0
    for i, lab in enumerate(labels, 1):
        img = cv2.imread(os.path.join(root, "test_set", lab["raw_file"]))
        pred = predict_tusimple(det, img, lab["h_samples"])
        a, p, n = bench(pred, lab["lanes"], lab["h_samples"])
        acc, fp, fn = acc + a, fp + p, fn + n
        if i % 250 == 0:
            print(f"[eval] {i}/{len(labels)}  acc={acc / i:.4f}", flush=True)
    n = len(labels)

    # Latency: model forward + decode + Bezier fit on one 256x144 frame.
    frame = cv2.imread(os.path.join(root, "test_set", labels[0]["raw_file"]))
    small = cv2.resize(frame, (det.infer_width, det.infer_height))
    for _ in range(20):
        det(small)
    times = []
    for _ in range(200):
        if det.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        det(small)
        if det.device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    gpu = torch.cuda.get_device_name(0) if det.device.type == "cuda" else "CPU"

    summary = {
        "frames": n,
        "accuracy": acc / n,
        "fp": fp / n,
        "fn": fn / n,
        "latency_ms_median": float(np.median(times)),
        "latency_ms_p95": float(np.percentile(times, 95)),
        "device": gpu,
        "checkpoint": args.checkpoint,
    }
    print(json.dumps(summary, indent=2))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
