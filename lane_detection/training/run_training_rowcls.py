import os
import sys
import random

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from lane_detection.training.pytorch_architectures.resnet18_rowcls import ResNet18RowCls
from lane_detection.training.training_tools.train import mbgd_rowcls, TRAIN_WIDTH, TRAIN_HEIGHT
from lane_detection.training.preprocess_resize import RESIZED_DATASET_ROOT
from lane_detection.training.run_training import merge_label_files, MERGED_LABELS_PATH

# Row-classifier checkpoints go to their own dir so the regression model the
# backend currently serves (trained_models/current/weights.pth) is left intact.
CHECKPOINT_DIR = "lane_detection/trained_models/rowcls"

NUM_LANES = 4
NUM_ROWS = 48
GRIDING = 100

EPOCHS = 40  # augmentation slows overfitting, so give it more room; best-val save keeps the peak
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
VAL_FRACTION = 0.1
SPLIT_SEED = 42  # same split as run_training.py so val is comparable

# --- Camera-direction robustness fine-tune ---------------------------------
# When FINETUNE is on, warm-start from the existing rowcls checkpoint and keep
# training with homography augmentation (pan/tilt/roll) turned up, so the model
# learns off-center vanishing points. Output goes to a SEPARATE dir so the
# original checkpoint the backend serves is preserved until you promote the new
# one (point LANE_MODEL_CHECKPOINT at it, or copy it over rowcls/weights.pth).
FINETUNE = os.getenv("ROWCLS_FINETUNE", "1") != "0"
FINETUNE_CHECKPOINT_DIR = "lane_detection/trained_models/rowcls_robust"
WARM_START_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "weights.pth")
FINETUNE_EPOCHS = 18          # shorter schedule -- we're refining, not learning from scratch
FINETUNE_LR = 5e-5            # slightly lower LR to avoid wrecking the warm-started weights
GEOM_PROB = 0.6               # fraction of augmented samples that get a homography warp
GEOM_STRENGTH = 1.0           # moderate pan/tilt/roll (see _sample_homography)


def main():
    print("[run_rowcls] Merging label files...")
    merge_label_files()

    checkpoint_dir = FINETUNE_CHECKPOINT_DIR if FINETUNE else CHECKPOINT_DIR
    epochs = FINETUNE_EPOCHS if FINETUNE else EPOCHS
    lr = FINETUNE_LR if FINETUNE else LEARNING_RATE
    # Baseline training uses the module default geom_prob (0.6); enable it only for
    # the robustness fine-tune to keep the original run's behavior unchanged.
    geom_prob = GEOM_PROB if FINETUNE else 0.0
    os.makedirs(checkpoint_dir, exist_ok=True)

    if not os.path.isdir(RESIZED_DATASET_ROOT):
        raise FileNotFoundError(
            f"{RESIZED_DATASET_ROOT} not found -- run "
            "`python -m lane_detection.training.preprocess_resize` once first."
        )

    with open(MERGED_LABELS_PATH, "r") as f:
        all_lines = [line for line in f.readlines() if line.strip()]
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(all_lines)
    val_count = int(len(all_lines) * VAL_FRACTION)
    val_lines = all_lines[:val_count]
    train_lines = all_lines[val_count:]
    print(f"[run_rowcls] Split {len(all_lines)} labels -> {len(train_lines)} train / {len(val_lines)} val")

    print("[run_rowcls] Building ResNet18RowCls...")
    model = ResNet18RowCls(NUM_LANES, NUM_ROWS, griding=GRIDING,
                           input_hw=(TRAIN_HEIGHT, TRAIN_WIDTH))

    if FINETUNE:
        if not os.path.exists(WARM_START_CHECKPOINT):
            raise FileNotFoundError(
                f"{WARM_START_CHECKPOINT} not found -- train the base row-classifier "
                "first (set ROWCLS_FINETUNE=0), then re-run to fine-tune from it."
            )
        ckpt = torch.load(WARM_START_CHECKPOINT, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        print(f"[run_rowcls] Fine-tune: warm-started from {WARM_START_CHECKPOINT} "
              f"-> saving to {checkpoint_dir} ({epochs} epochs, lr={lr}, "
              f"geom_prob={geom_prob}, geom_strength={GEOM_STRENGTH}).")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    print("[run_rowcls] Model built. Starting training...")

    mbgd_rowcls(
        model,
        train_lines,
        optimizer,
        epochs=epochs,
        images_dir=RESIZED_DATASET_ROOT,
        base_dir=checkpoint_dir,
        batch_size=BATCH_SIZE,
        val_lines=val_lines,
        griding=GRIDING,
        geom_prob=geom_prob,
        geom_strength=GEOM_STRENGTH,
    )
    print("[run_rowcls] Training complete.")


if __name__ == "__main__":
    main()
