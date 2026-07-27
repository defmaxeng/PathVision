"""Preview the trained lane model on random labeled dataset images.

Renders predicted lane points against the ground-truth points on each sampled
image, labels each with its per-image error, and (best-effort) also produces the
real Lane_Visual product overlay. Saves PNGs so predictions can be inspected
without a display.

Run from the project root:
    python -m lane_detection.visualization.preview_predictions --n 6
"""
import os
import sys
import math
import random
import argparse

import cv2
import numpy as np
import torch
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from lane_detection.training.pytorch_architectures.resnet18 import ResNet18
from lane_detection.training.pytorch_architectures.resnet18_rowcls import ResNet18RowCls
from lane_detection.training.training_tools.train import (
    load_tusimple_line,
    eval_cubic_bezier,
    eval_quadratic_bezier,
    TRAIN_WIDTH,
    TRAIN_HEIGHT,
    IMG_WIDTH,
    OUT_ROWS,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from lane_detection.training.training_tools.bezier_loss import (
    fit_beziers_from_rows,
    fit_quadratic_beziers_from_rows,
)
from lane_detection.training.preprocess_resize import RESIZED_DATASET_ROOT
from lane_detection.visualization.visualize_lanes import Lane_Visual

MERGED_LABELS_PATH = "datasets/tusimple/TUSimple/train_set/all_labels.jsonl"
DEFAULT_CHECKPOINT = "lane_detection/trained_models/current/weights.pth"
DEFAULT_OUT = os.path.join(
    os.environ.get("TEMP", "/tmp"),
    "claude",
    "C--Users-maxen-OneDrive-Desktop-Neural-Networks-lane-detection",
    "184a8c81-38fd-431e-916a-3eae16490a75",
    "scratchpad",
    "previews",
)

# Same y-grid Lane_Visual uses (linspace(w*240/1280, w*710/1280, OUT_ROWS)).
H_SAMPLES = np.linspace(TRAIN_WIDTH * 240 / IMG_WIDTH, TRAIN_WIDTH * 710 / IMG_WIDTH, OUT_ROWS)

UPSCALE = 4
GT_COLOR = (0, 220, 0)      # green  (BGR)
PRED_COLOR = (0, 0, 255)    # red    (BGR)


def draw_comparison(img_bgr, pred, gt, present=None, scale=UPSCALE):
    """Return an upscaled overlay: ground-truth (green) vs predicted (red) points.

    If `present` (bool array shaped like pred) is given, predicted points are only
    drawn on rows the model marked present — so the row-classifier's absent rows
    (the ones that were garbage in the regression model) simply don't render.
    """
    canvas = cv2.resize(img_bgr, (img_bgr.shape[1] * scale, img_bgr.shape[0] * scale),
                        interpolation=cv2.INTER_NEAREST)
    for lane_idx in range(pred.shape[0]):
        # Ground truth: only points that are present (x != -2).
        gt_pts = [(int(x * scale), int(y * scale))
                  for x, y in zip(gt[lane_idx], H_SAMPLES) if x != -2]
        for px, py in gt_pts:
            cv2.circle(canvas, (px, py), 3, GT_COLOR, -1, lineType=cv2.LINE_AA)
        # Prediction: drawn as a thin polyline + dots, skipping absent rows.
        pred_pts = []
        for row_idx, (x, y) in enumerate(zip(pred[lane_idx], H_SAMPLES)):
            if present is not None and not present[lane_idx, row_idx]:
                continue
            pred_pts.append([int(x * scale), int(y * scale)])
        if len(pred_pts) >= 2:
            arr = np.array(pred_pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [arr], False, PRED_COLOR, 1, cv2.LINE_AA)
        for px, py in pred_pts:
            cv2.circle(canvas, (px, py), 2, PRED_COLOR, -1, lineType=cv2.LINE_AA)
    return canvas


def fit_bezier_from_rows(x_norm, present, min_present=3):
    """Post-hoc *quadratic*-Bezier fit to the row-classifier's decoded points, on
    this module's y-grid. Thin wrapper over the shared fitter (see bezier_loss).
    Matches what the backend now serves (degree-2 -> single-curvature 'C')."""
    return fit_quadratic_beziers_from_rows(x_norm, present, H_SAMPLES / TRAIN_HEIGHT,
                                           min_present=min_present)


def draw_bezier(img_bgr, ctrl_norm, gt, present, scale=UPSCALE):
    """Overlay: ground-truth points (green) vs the model's sampled Bezier curves
    (red). ctrl_norm is (lanes,K,2) in [0,1]^2 -- K==3 (post-hoc quadratic fit) or
    K==4 (learned cubic head); the sampler and the min-present threshold are
    chosen from K. A lane's curve is only drawn if the row head marked enough rows
    present."""
    canvas = cv2.resize(img_bgr, (img_bgr.shape[1] * scale, img_bgr.shape[0] * scale),
                        interpolation=cv2.INTER_NEAREST)
    n_ctrl = ctrl_norm.shape[1]
    sampler = eval_quadratic_bezier if n_ctrl == 3 else eval_cubic_bezier
    min_present = n_ctrl
    for lane_idx in range(ctrl_norm.shape[0]):
        gt_pts = [(int(x * scale), int(y * scale))
                  for x, y in zip(gt[lane_idx], H_SAMPLES) if x != -2]
        for px, py in gt_pts:
            cv2.circle(canvas, (px, py), 3, GT_COLOR, -1, lineType=cv2.LINE_AA)
        if present is not None and int(present[lane_idx].sum()) < min_present:
            continue
        if not np.isfinite(ctrl_norm[lane_idx]).all():
            continue
        P = ctrl_norm[lane_idx].astype(np.float64).copy()
        P[:, 0] *= TRAIN_WIDTH
        P[:, 1] *= TRAIN_HEIGHT
        curve = sampler(P, num_samples=100) * scale
        cv2.polylines(canvas, [curve.astype(np.int32).reshape(-1, 1, 2)],
                      False, PRED_COLOR, 2, cv2.LINE_AA)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6, help="number of random images")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--head", choices=["regression", "rowcls", "bezier"], default="regression",
                    help="which model head to preview")
    ap.add_argument("--bezier", action="store_true",
                    help="with --head rowcls: fit a cubic Bezier post-hoc to the "
                         "decoded rowcls points instead of using a learned head")
    ap.add_argument("--checkpoint", default=None,
                    help="checkpoint path; defaults per --head")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--split", choices=["all", "train", "val"], default="all",
                    help="sample from the same 90/10 split run_training used (seed 42)")
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    default_ckpt = {
        "regression": DEFAULT_CHECKPOINT,
        "rowcls": "lane_detection/trained_models/rowcls/weights.pth",
        "bezier": "lane_detection/trained_models/bezier/weights.pth",
    }
    checkpoint = args.checkpoint or default_ckpt[args.head]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.head in ("rowcls", "bezier"):
        model = ResNet18RowCls(4, OUT_ROWS, with_bezier=(args.head == "bezier"),
                               input_hw=(TRAIN_HEIGHT, TRAIN_WIDTH))
    else:
        model = ResNet18(4, OUT_ROWS)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    print(f"[preview] loaded {checkpoint} (head={args.head}) on {device}")

    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    with open(MERGED_LABELS_PATH) as f:
        lines = [l for l in f.readlines() if l.strip()]

    # Reproduce run_training's split (SPLIT_SEED=42, VAL_FRACTION=0.1) so --split val
    # shows honest held-out generalization rather than memorized training images.
    if args.split != "all":
        split_rng = random.Random(42)
        shuffled = list(lines)
        split_rng.shuffle(shuffled)
        val_count = int(len(shuffled) * 0.1)
        lines = shuffled[:val_count] if args.split == "val" else shuffled[val_count:]
    print(f"[preview] sampling {args.n} from '{args.split}' pool of {len(lines)} images")
    sample = random.sample(lines, min(args.n, len(lines)))

    width_scale = TRAIN_WIDTH / IMG_WIDTH
    rms_list = []
    product_failures = []

    for i, line in enumerate(sample):
        img_path, gt_lanes = load_tusimple_line(line, RESIZED_DATASET_ROOT, width_scale=width_scale)
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"[preview] {i}: could not read {img_path}, skipping")
            continue
        img_bgr = cv2.resize(img_bgr, (TRAIN_WIDTH, TRAIN_HEIGHT))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        tensor = preprocess(img_rgb).unsqueeze(0).to(device)
        present = None
        output = None
        bezier_ctrl = None
        with torch.no_grad():
            if args.head in ("rowcls", "bezier"):
                out = model(tensor)
                logits = out["row_logits"]
                x_norm, pres = model.decode(logits)
                pred_px = (x_norm.squeeze(0) * TRAIN_WIDTH).cpu().numpy()   # (4,48) pixels
                present = pres.squeeze(0).cpu().numpy()                     # (4,48) bool
                if args.head == "bezier":
                    bezier_ctrl = out["bezier"].squeeze(0).cpu().numpy()   # (4,4,2) normalized
                elif args.head == "rowcls" and args.bezier:
                    # Post-hoc fit: cubic Bezier through the decoded rowcls points.
                    bezier_ctrl = fit_bezier_from_rows(x_norm.squeeze(0).cpu().numpy(), present)
            else:
                output = model(tensor)                                     # (1,4,48) normalized
                pred_px = (output.squeeze(0) * TRAIN_WIDTH).cpu().numpy()

        # Per-image error over valid (present) ground-truth points.
        gt_arr = np.array(gt_lanes, dtype=np.float32)
        mask = (gt_arr != -2)
        valid = int(mask.sum())
        if valid > 0:
            mse = float((((pred_px - np.where(mask, gt_arr, pred_px)) ** 2)[mask]).mean())
            rms = math.sqrt(mse)
            rms_list.append(rms)
        else:
            rms = float("nan")

        if bezier_ctrl is not None:
            overlay = draw_bezier(img_bgr, bezier_ctrl, gt_arr, present=present)
        else:
            overlay = draw_comparison(img_bgr, pred_px, gt_arr, present=present)
        cv2.putText(overlay, f"RMS {rms:.1f}px  (green=GT, red=pred)", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        out_path = os.path.join(args.out, f"preview_{i}.png")
        cv2.imwrite(out_path, overlay)
        print(f"[preview] {i}: {os.path.basename(img_path)}  RMS={rms:.1f}px  valid_pts={valid}  -> {out_path}")

        # Best-effort real product overlay (regression head only: Lane_Visual expects
        # the raw (1,4,48) x-grid; the rowcls decode path is validated via the point
        # overlay above, and Phase B will add a proper Bezier render).
        if output is None:
            continue
        try:
            product = Lane_Visual(output * TRAIN_WIDTH, (TRAIN_WIDTH, TRAIN_HEIGHT), img_bgr.copy())
            product_img = product.get_image(markers=True, center_lane=True, left_lane=True,
                                            right_lane=True, visualize=False)
            product_img = cv2.resize(product_img, (TRAIN_WIDTH * UPSCALE, TRAIN_HEIGHT * UPSCALE),
                                    interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(args.out, f"preview_{i}_product.png"), product_img)
        except Exception as e:
            product_failures.append((i, str(e)))

    if rms_list:
        print(f"[preview] mean RMS over {len(rms_list)} images: {sum(rms_list)/len(rms_list):.1f}px")
    if product_failures:
        print(f"[preview] product overlay failed on {len(product_failures)} image(s): "
              + ", ".join(f"#{i} ({err[:60]})" for i, err in product_failures))
    print(f"[preview] done. images written to {args.out}")


if __name__ == "__main__":
    main()
