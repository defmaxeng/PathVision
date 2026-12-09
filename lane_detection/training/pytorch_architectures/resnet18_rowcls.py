import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


class ResNet18RowCls(nn.Module):
    """UFLD-style row-wise lane classifier.

    For each (lane, row) the model predicts a distribution over `griding`
    horizontal location bins plus one extra "absent" class (index == griding),
    i.e. "this lane has no point on this row". Unlike the plain regression head
    (which is forced to emit an x for every row), the absent class lets the model
    stop a lane where it actually ends.

    Output: dict with
      "row_logits": (B, num_lanes, num_rows, griding + 1)

    `with_bezier` is reserved for Phase B (a cascaded Bezier head); it is not
    wired up yet.
    """

    def __init__(self, num_lanes=4, num_rows=48, griding=100, pretrained=True,
                 with_bezier=False, input_hw=(144, 256)):
        super().__init__()
        self.num_lanes = num_lanes
        self.num_rows = num_rows
        self.griding = griding
        self.with_bezier = with_bezier

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        # Drop avgpool + fc -> keep the spatial feature map (B, 512, H/32, W/32).
        # Keeping the map (not the global-pooled vector) is the whole point of the
        # row-wise head: it preserves the horizontal information the regression
        # head threw away.
        self.features = nn.Sequential(*list(backbone.children())[:-2])

        # Infer the flattened feature size with a dummy forward so the classifier
        # is built EAGERLY in __init__ (its params must exist before the optimizer
        # is created in run_training, and we don't want to hardcode the spatial map
        # size in case the input resolution changes).
        with torch.no_grad():
            dummy = torch.zeros(1, 3, input_hw[0], input_hw[1])
            flat = torch.flatten(self.features(dummy), 1).size(1)

        self.classifier = nn.Sequential(
            nn.Linear(flat, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(2048, num_lanes * num_rows * (griding + 1)),
        )

        # Phase B: a small per-lane MLP that consumes the row head's per-row
        # (soft-argmax x, presence) and regresses 4 cubic-Bezier control points.
        # This is the *cascade*: the curve is an explicit function of the
        # row-classifier output, so it stays consistent with it.
        self.bezier_mlp = None
        if with_bezier:
            self.bezier_mlp = nn.Sequential(
                nn.Linear(2 * num_rows, 128),
                nn.ReLU(inplace=True),
                nn.Linear(128, 4 * 2),
            )

    def _soft_decode(self, row_logits):
        """Differentiable: (x_norm, p_present), both (B, lanes, rows) floats.

        x_norm = soft-argmax over the location bins (in [0,1]); p_present =
        1 - P(absent). Shared by decode() and the Bezier cascade.
        """
        G = self.griding
        loc = F.softmax(row_logits[..., :G], dim=-1)      # (B, lanes, rows, G)
        bins = torch.arange(G, device=row_logits.device, dtype=loc.dtype)
        x_norm = ((loc * bins).sum(dim=-1) + 0.5) / G     # (B, lanes, rows)
        p_present = 1.0 - F.softmax(row_logits, dim=-1)[..., G]
        return x_norm, p_present

    def forward(self, x):
        feat = self.features(x)                    # (B, 512, h, w)
        feat = torch.flatten(feat, 1)              # (B, 512*h*w)
        logits = self.classifier(feat)             # (B, lanes*rows*(G+1))
        row_logits = logits.view(x.size(0), self.num_lanes, self.num_rows, self.griding + 1)
        out = {"row_logits": row_logits}
        if self.bezier_mlp is not None:
            x_norm, p_present = self._soft_decode(row_logits)          # (B, lanes, rows)
            cascade_in = torch.cat([x_norm, p_present], dim=-1)        # (B, lanes, 2*rows)
            B, L = x_norm.shape[0], x_norm.shape[1]
            ctrl = self.bezier_mlp(cascade_in.reshape(B * L, -1))      # (B*L, 8)
            out["bezier"] = torch.sigmoid(ctrl).reshape(B, L, 4, 2)    # (B,lanes,4,2) in [0,1]^2
        return out

    def decode(self, row_logits, absent_threshold=0.5, local_window=4):
        """Decode row logits into per-row x (in [0,1]) and a boolean present mask
        (P(absent) < threshold).

        x is the expectation over a +-`local_window`-bin window around the most
        likely bin, not over all bins: when a row is ambiguous between two lane
        positions (e.g. a faded dashed line vs. a seam), the full soft-argmax
        averages the two modes and lands *between* them on bare road. Restricting
        to the peak keeps sub-bin precision without that failure (+3.6 pts TuSimple
        accuracy on a 700-frame sample). Pass local_window=None for the old behaviour.
        """
        if local_window is None:
            x_norm, p_present = self._soft_decode(row_logits)
        else:
            G = self.griding
            loc = F.softmax(row_logits[..., :G], dim=-1)
            bins = torch.arange(G, device=row_logits.device, dtype=loc.dtype)
            peak = loc.argmax(dim=-1, keepdim=True)
            w = loc * ((bins - peak).abs() <= local_window).to(loc.dtype)
            w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            x_norm = ((w * bins).sum(dim=-1) + 0.5) / G
            p_present = 1.0 - F.softmax(row_logits, dim=-1)[..., G]
        present = p_present > (1.0 - absent_threshold)
        return x_norm, present
