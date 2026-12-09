"""Single-frame lane inference shared by the live backend and offline tools.

``LaneDetector`` wraps the row-classification network and turns one BGR frame
into the two things every consumer needs:

* ``lane_curves`` - one quadratic Bezier (3 control points) per detected lane,
  sorted left -> right by where the lane meets the bottom of the frame;
* ``lane_points`` - the raw decoded per-row points the curves were fit to.

Both are in *inference pixel coordinates* (``infer_width`` x ``infer_height``).
"""

from __future__ import annotations

import os
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torchvision import transforms

from lane_detection.training.pytorch_architectures.resnet18_rowcls import ResNet18RowCls
from lane_detection.training.training_tools.bezier_loss import fit_quadratic_beziers_from_rows
from lane_detection.training.training_tools.train import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    _row_y_norm,
)

DEFAULT_CHECKPOINT = "lane_detection/trained_models/rowcls_robust/weights.pth"
NUM_LANES = 4
NUM_ROWS = 48

Curve = List[List[float]]


class LaneDetector:
    def __init__(self, checkpoint: str | None = None, infer_width: int = 256,
                 infer_height: int = 144, device: str | torch.device | None = None):
        self.infer_width = infer_width
        self.infer_height = infer_height
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = ResNet18RowCls(NUM_LANES, NUM_ROWS, pretrained=False,
                                    input_hw=(infer_height, infer_width))
        self.checkpoint = checkpoint or DEFAULT_CHECKPOINT
        self.loaded = False
        if os.path.exists(self.checkpoint):
            ckpt = torch.load(self.checkpoint, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
            self.loaded = True
        self.model.to(self.device).eval()

        # Fixed normalized row-y grid (y=240..710 of a 720p frame over 48 rows),
        # shared with training so decoded x's land on the rows they were trained on.
        self.y_norm = _row_y_norm(NUM_ROWS, "cpu").numpy()
        # Must match training exactly (ImageNet normalization).
        self.preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    @torch.no_grad()
    def decode(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Raw model output for one frame: (x_norm, present), each (lanes, rows)."""
        # Default (bilinear) interpolation on purpose: it's what preprocess_resize
        # used to build the training set.
        frame = cv2.resize(frame_bgr, (self.infer_width, self.infer_height))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = self.preprocess(rgb).unsqueeze(0).to(self.device)
        out = self.model(tensor)
        x_norm, present = self.model.decode(out["row_logits"])
        return x_norm.squeeze(0).cpu().numpy(), present.squeeze(0).cpu().numpy()

    def __call__(self, frame_bgr: np.ndarray) -> Tuple[List[Curve], List[List[List[float]]]]:
        x_norm, present = self.decode(frame_bgr)
        return self.postprocess(x_norm, present)

    def postprocess(self, x_norm: np.ndarray, present: np.ndarray):
        W, H = self.infer_width, self.infer_height
        lane_points = []
        for lane in range(x_norm.shape[0]):
            pts = [[float(x_norm[lane, r] * W), float(self.y_norm[r] * H)]
                   for r in range(x_norm.shape[1]) if present[lane, r]]
            if pts:
                lane_points.append(pts)

        # Quadratic (not cubic) Bezier: degree 2 can't inflect, so a lane renders
        # as one smooth "C" instead of a spurious "S".
        ctrl = fit_quadratic_beziers_from_rows(x_norm, present, self.y_norm)
        lane_curves = [
            [[float(px * W), float(py * H)] for px, py in lane_ctrl]
            for lane_ctrl in ctrl
            if np.isfinite(lane_ctrl).all()
        ]
        # Left -> right by the near (bottom) endpoint, independent of model slot order.
        lane_curves.sort(key=lambda c: c[-1][0])
        return lane_curves, lane_points
