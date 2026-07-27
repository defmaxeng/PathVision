import os
import sys
import random

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from lane_detection.training.pytorch_architectures.resnet18_rowcls import ResNet18RowCls
from lane_detection.training.training_tools.train import mbgd_bezier, TRAIN_WIDTH, TRAIN_HEIGHT
from lane_detection.training.preprocess_resize import RESIZED_DATASET_ROOT
from lane_detection.training.run_training import merge_label_files, MERGED_LABELS_PATH

# Warm-start from the shored-up Phase A row-classifier; save Phase B separately.
PHASE_A_CHECKPOINT = "lane_detection/trained_models/rowcls/weights.pth"
CHECKPOINT_DIR = "lane_detection/trained_models/bezier"

NUM_LANES = 4
NUM_ROWS = 48
GRIDING = 100

EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
BEZIER_WEIGHT = 1.0
VAL_FRACTION = 0.1
SPLIT_SEED = 42


def main():
    print("[run_bezier] Merging label files...")
    merge_label_files()
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    if not os.path.isdir(RESIZED_DATASET_ROOT):
        raise FileNotFoundError(f"{RESIZED_DATASET_ROOT} not found -- run preprocess_resize first.")
    if not os.path.exists(PHASE_A_CHECKPOINT):
        raise FileNotFoundError(
            f"{PHASE_A_CHECKPOINT} not found -- train Phase A "
            "(`python -m lane_detection.training.run_training_rowcls`) first.")

    with open(MERGED_LABELS_PATH, "r") as f:
        all_lines = [line for line in f.readlines() if line.strip()]
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(all_lines)
    val_count = int(len(all_lines) * VAL_FRACTION)
    val_lines = all_lines[:val_count]
    train_lines = all_lines[val_count:]
    print(f"[run_bezier] Split {len(all_lines)} labels -> {len(train_lines)} train / {len(val_lines)} val")

    print("[run_bezier] Building ResNet18RowCls(with_bezier=True) and warm-starting from Phase A...")
    model = ResNet18RowCls(NUM_LANES, NUM_ROWS, griding=GRIDING, with_bezier=True,
                           input_hw=(TRAIN_HEIGHT, TRAIN_WIDTH))
    ckpt = torch.load(PHASE_A_CHECKPOINT, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    # Expect the only "missing" keys to be the fresh bezier_mlp; nothing unexpected.
    print(f"[run_bezier] warm-start: {len(missing)} missing (fresh bezier head), "
          f"{len(unexpected)} unexpected")

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    print("[run_bezier] Starting training...")
    mbgd_bezier(
        model,
        train_lines,
        optimizer,
        epochs=EPOCHS,
        images_dir=RESIZED_DATASET_ROOT,
        base_dir=CHECKPOINT_DIR,
        batch_size=BATCH_SIZE,
        val_lines=val_lines,
        griding=GRIDING,
        bezier_weight=BEZIER_WEIGHT,
    )
    print("[run_bezier] Training complete.")


if __name__ == "__main__":
    main()
