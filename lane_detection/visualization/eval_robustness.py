"""Measure whether the camera-direction fine-tune actually bought robustness.

The training log's Val CE/RMS is computed on CLEAN (centered, forward-facing) val
frames, so it only tells you the fine-tune didn't *regress* the canonical case --
it says nothing about off-center aim, which is the whole point of the augmentation.

This script evaluates a checkpoint on the val split with the SAME pan/zoom warp the
augmentation applies (`_geometric_augment_pair`), using a fixed per-image seed so
two checkpoints see identical warps -> a fair A/B. Run it for the baseline and the
robust model, with and without --warp:

    python -m lane_detection.visualization.eval_robustness --checkpoint lane_detection/trained_models/rowcls/weights.pth --warp
    python -m lane_detection.visualization.eval_robustness --checkpoint lane_detection/trained_models/rowcls_robust/weights.pth --warp

Interpretation: on --warp, the robust model should have clearly lower CE / RMS than
the baseline. On --no-warp (default), the two should be about the same (no regression).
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

from lane_detection.training.pytorch_architectures.resnet18_rowcls import ResNet18RowCls
from lane_detection.training.training_tools.train import (
    load_tusimple_line,
    _geometric_augment_pair,
    TRAIN_WIDTH,
    TRAIN_HEIGHT,
    IMG_WIDTH,
    OUT_ROWS,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from lane_detection.training.preprocess_resize import RESIZED_DATASET_ROOT

MERGED_LABELS_PATH = "datasets/tusimple/TUSimple/train_set/all_labels.jsonl"
GRIDING = 100


def val_lines():
    """Reproduce run_training_rowcls's seed-42 90/10 split -> the val 10%."""
    with open(MERGED_LABELS_PATH) as f:
        lines = [l for l in f.readlines() if l.strip()]
    rng = random.Random(42)
    rng.shuffle(lines)
    return lines[: int(len(lines) * 0.1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--warp", action="store_true",
                    help="apply the pan/zoom augmentation to each val image")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234,
                    help="base seed; each image warped with seed+index (shared across runs)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet18RowCls(4, OUT_ROWS, griding=GRIDING, input_hw=(TRAIN_HEIGHT, TRAIN_WIDTH))
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()

    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    width_scale = TRAIN_WIDTH / IMG_WIDTH
    ce_crit = torch.nn.CrossEntropyLoss()

    lines = val_lines()
    total_ce = 0.0
    sq_err = 0.0
    n_pts = 0
    n_img = 0
    with torch.no_grad():
        for i, line in enumerate(lines):
            path, lanes = load_tusimple_line(line, RESIZED_DATASET_ROOT, width_scale=width_scale)
            img = cv2.imread(path)
            if img is None:
                continue
            img = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (TRAIN_WIDTH, TRAIN_HEIGHT))
            if args.warp:
                random.seed(args.seed + i)          # identical warp across checkpoints
                img, lanes = _geometric_augment_pair(img, lanes, OUT_ROWS, strength=args.strength)

            tensor = preprocess(img).unsqueeze(0).to(device)
            lt = torch.tensor(lanes, dtype=torch.float32)
            mask = (lt != -2).float()
            lt[lt == -2] = 0.0
            lanes_norm = (lt / TRAIN_WIDTH).unsqueeze(0).to(device)
            mask = mask.unsqueeze(0).to(device)

            logits = model(tensor)["row_logits"]
            bins = torch.clamp((lanes_norm * GRIDING).long(), 0, GRIDING - 1)
            targets = torch.where(mask.bool(), bins, torch.full_like(bins, GRIDING))
            total_ce += ce_crit(logits.reshape(-1, GRIDING + 1), targets.reshape(-1)).item()

            x_norm, _ = model.decode(logits)
            err_px = (x_norm - lanes_norm) * mask * TRAIN_WIDTH
            sq_err += float((err_px ** 2).sum().item())
            n_pts += int(mask.sum().item())
            n_img += 1

    rms = math.sqrt(sq_err / max(n_pts, 1))
    print(f"checkpoint : {args.checkpoint}")
    print(f"mode       : {'WARPED (pan/zoom)' if args.warp else 'clean'}  (strength={args.strength})")
    print(f"val images : {n_img}   present points: {n_pts}")
    print(f"mean CE    : {total_ce / max(n_img, 1):.4f}")
    print(f"decoded RMS: {rms:.1f}px")


if __name__ == "__main__":
    main()
