import os
import sys
import random

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from lane_detection.training.pytorch_architectures.resnet18 import ResNet18
from lane_detection.training.training_tools.maskedMSELoss import MaskedMSELoss
from lane_detection.training.training_tools.train import mbgd
from lane_detection.training.preprocess_resize import RESIZED_DATASET_ROOT

DATASET_ROOT = "datasets/tusimple/TUSimple/train_set"
LABEL_FILES = [
    "label_data_0313.json",
    "label_data_0531.json",
    "label_data_0601.json",
]
MERGED_LABELS_PATH = os.path.join(DATASET_ROOT, "all_labels.jsonl")
CHECKPOINT_DIR = "lane_detection/trained_models/current"

EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
VAL_FRACTION = 0.1  # held-out split for train-vs-val loss tracking
SPLIT_SEED = 42


def merge_label_files():
    if os.path.exists(MERGED_LABELS_PATH):
        return
    with open(MERGED_LABELS_PATH, "w") as out_f:
        for label_file in LABEL_FILES:
            with open(os.path.join(DATASET_ROOT, label_file)) as in_f:
                out_f.writelines(in_f.readlines())
    print(f"[run_training] merged {len(LABEL_FILES)} label files -> {MERGED_LABELS_PATH}")


def main():
    print("[run_training] Merging label files...")
    merge_label_files()
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    if not os.path.isdir(RESIZED_DATASET_ROOT):
        raise FileNotFoundError(
            f"{RESIZED_DATASET_ROOT} not found -- run "
            "`python -m lane_detection.training.preprocess_resize` once first "
            "to generate the resized training images."
        )

    # Split labels into train/val with a fixed seed so the split is reproducible
    # across runs (lets us compare train-vs-val loss meaningfully).
    with open(MERGED_LABELS_PATH, "r") as f:
        all_lines = [line for line in f.readlines() if line.strip()]
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(all_lines)
    val_count = int(len(all_lines) * VAL_FRACTION)
    val_lines = all_lines[:val_count]
    train_lines = all_lines[val_count:]
    print(f"[run_training] Split {len(all_lines)} labels -> {len(train_lines)} train / {len(val_lines)} val")

    print("[run_training] Building model...")
    model = ResNet18(4, 48)
    criterion = MaskedMSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    print("[run_training] Model built. Starting training...")

    mbgd(
        model,
        train_lines,
        criterion,
        optimizer,
        epochs=EPOCHS,
        images_dir=RESIZED_DATASET_ROOT,
        base_dir=CHECKPOINT_DIR,
        batch_size=BATCH_SIZE,
        val_lines=val_lines,
    )
    print("[run_training] Training complete.")


if __name__ == "__main__":
    main()
