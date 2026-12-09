"""Plot validation lane-position error per epoch for each model iteration.

Reads the ``loss.txt`` logs under lane_detection/trained_models/ and writes
docs/media/training_curves.png.
"""

from __future__ import annotations

import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [
    ("rowcls", "Row classifier (base, 40 ep)", "#3b7dd8"),
    ("rowcls_robust", "+ camera-pose augmentation fine-tune", "#e0882a"),
]
EPOCH = re.compile(r"Epoch \[(\d+)/\d+\].*?Val RMS: ([\d.]+)px")


def read(run):
    path = os.path.join(ROOT, "lane_detection", "trained_models", run, "loss.txt")
    with open(path) as f:
        return [(int(m.group(1)), float(m.group(2))) for m in map(EPOCH.search, f) if m]


def main():
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=150)
    offset = 0
    for run, label, color in RUNS:
        pts = read(run)
        if not pts:
            continue
        xs = [offset + e for e, _ in pts]
        ax.plot(xs, [r for _, r in pts], color=color, lw=2, label=label)
        offset = xs[-1]
    ax.set_xlabel("epoch")
    ax.set_ylabel("val lane error (px @ 256x144)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    out = os.path.join(ROOT, "docs", "media", "training_curves.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
