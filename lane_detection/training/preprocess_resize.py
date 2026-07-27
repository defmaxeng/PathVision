import os
import sys
import json

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from lane_detection.training.training_tools.train import TRAIN_WIDTH, TRAIN_HEIGHT

RAW_DATASET_ROOT = "datasets/tusimple/TUSimple/train_set"
RESIZED_DATASET_ROOT = f"datasets/tusimple/TUSimple/train_set_{TRAIN_WIDTH}x{TRAIN_HEIGHT}"
MERGED_LABELS_PATH = os.path.join(RAW_DATASET_ROOT, "all_labels.jsonl")


def resize_dataset():
    if not os.path.exists(MERGED_LABELS_PATH):
        raise FileNotFoundError(
            f"{MERGED_LABELS_PATH} not found -- run run_training.py once first "
            "so it merges the label files, then re-run this script."
        )

    with open(MERGED_LABELS_PATH) as f:
        lines = f.readlines()

    raw_files = sorted({json.loads(line)["raw_file"] for line in lines})
    print(f"[preprocess] {len(raw_files)} unique images to resize to {TRAIN_WIDTH}x{TRAIN_HEIGHT}...")
    print(f"[preprocess] Output dir: {RESIZED_DATASET_ROOT}")

    resized = 0
    skipped = 0
    failed = 0

    for i, raw_file in enumerate(raw_files, 1):
        dst_path = os.path.join(RESIZED_DATASET_ROOT, raw_file)

        if os.path.exists(dst_path):
            skipped += 1
        else:
            src_path = os.path.join(RAW_DATASET_ROOT, raw_file)
            img = cv2.imread(src_path)
            if img is None:
                print(f"[preprocess] WARNING: failed to read {src_path}, skipping")
                failed += 1
            else:
                os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                img = cv2.resize(img, (TRAIN_WIDTH, TRAIN_HEIGHT))
                cv2.imwrite(dst_path, img)
                resized += 1

        if i % 200 == 0 or i == len(raw_files):
            print(f"[preprocess] {i}/{len(raw_files)} processed "
                  f"({resized} resized, {skipped} already done, {failed} failed)")

    print(f"[preprocess] Done. {resized} resized, {skipped} already existed, {failed} failed.")


if __name__ == "__main__":
    resize_dataset()
