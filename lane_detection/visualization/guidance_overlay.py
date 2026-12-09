"""Ground-plane chevron guidance overlay (Python reference implementation).

This module is the offline twin of the chevron renderer in ``pwa/app.js``: it is
what ``scripts/render_demo.py`` uses to produce the README demo, and it is the
place the math is documented and unit-tested. The two implementations share the
same constants and the same geometry, so the GIF shows what the phone shows.

Geometry in one paragraph
-------------------------
The lane model gives us lane *boundaries* as quadratic Beziers in image space.
On a flat road seen by a pinhole camera, the image row of a ground point at
forward distance ``D`` is ``y = y_h + K / D`` (``y_h`` = horizon row), and lane
width in pixels is linear in ``y - y_h``. We estimate ``y_h`` from the vanishing
point of the two ego-lane boundaries, fit the lane-width slope by least squares,
and from those two numbers recover the ground plane up to the focal length.
Chevrons are then defined *on the road* (metres, in a frame that follows the
guidance path) and each polygon vertex is projected back to the image. That is
what makes them foreshorten, shrink, bunch up toward the horizon, bend with the
lane, and slide toward the camera exactly as fast as the road does when the
path is advanced by the distance travelled.

The guidance path stays centred between the ego lane markers. When an exit is
pending (and a lane exists to the right), the path's lateral offset eases from
the ego lane centre (0) to the right lane centre (1) over a stretch of road
ahead, so the trail crosses exactly one lane marker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Tunables (kept in sync with pwa/app.js)
# ---------------------------------------------------------------------------
LANE_WIDTH_M = 3.7            # US interstate lane width
HFOV_DEG = 48.0               # assumed horizontal field of view of the camera

CHEVRON_WIDTH_M = 1.8         # tip-to-tip span of one chevron across the road
CHEVRON_LENGTH_M = 1.5        # how far the tip sits ahead of the arm ends
CHEVRON_THICK_M = 0.9         # arm thickness, measured along the road
CHEVRON_STRIDE_M = 3.8        # distance between consecutive chevrons

NEAR_FADE_M = 3.5             # trail fades in over this distance past the bottom edge
TRAIL_FAR_M = 55.0            # trail fades out by here
FADE_FAR_START_M = 28.0       # start fading toward TRAIL_FAR_M

MERGE_START_M = 6.0           # begin easing toward the next lane this far ahead
MERGE_END_M = 32.0            # fully centred in the next lane from here on
MERGE_RAMP_FRAMES = 12        # frames for the merge to "swing in" once triggered

COLOR_CRUISE = (245, 214, 64)  # BGR of #40D6F5 (cyan)
COLOR_EXIT = (120, 220, 80)    # BGR of #50DC78 (PWA exit green)
FILL_ALPHA = 0.88
GLOW_ALPHA = 0.55

SS = 3                         # supersampling factor for anti-aliased polygons


# ---------------------------------------------------------------------------
# Curve helpers
# ---------------------------------------------------------------------------
def bezier_points(ctrl: np.ndarray, n: int = 64) -> np.ndarray:
    """Sample a quadratic Bezier (3x2 control points) at ``n`` parameters."""
    ctrl = np.asarray(ctrl, dtype=np.float64)
    t = np.linspace(0.0, 1.0, n)[:, None]
    u = 1.0 - t
    return u * u * ctrl[0] + 2 * u * t * ctrl[1] + t * t * ctrl[2]


class LaneCurve:
    """A lane boundary as a function x(y), sampled from its Bezier."""

    def __init__(self, ctrl: np.ndarray):
        pts = bezier_points(ctrl, 96)
        order = np.argsort(pts[:, 1])
        self.ys = pts[order, 1]
        self.xs = pts[order, 0]
        self.ctrl = np.asarray(ctrl, dtype=np.float64)

    @property
    def y_top(self) -> float:
        return float(self.ys[0])

    @property
    def y_bottom(self) -> float:
        return float(self.ys[-1])

    def x_at(self, y):
        """x at image row(s) ``y``; linear extrapolation past the ends."""
        y = np.asarray(y, dtype=np.float64)
        x = np.interp(y, self.ys, self.xs)
        # Extrapolate with the end slopes so far/near chevrons don't freeze.
        k = max(4, len(self.ys) // 12)
        lo_slope = (self.xs[k] - self.xs[0]) / max(self.ys[k] - self.ys[0], 1e-6)
        hi_slope = (self.xs[-1] - self.xs[-1 - k]) / max(self.ys[-1] - self.ys[-1 - k], 1e-6)
        x = np.where(y < self.ys[0], self.xs[0] + (y - self.ys[0]) * lo_slope, x)
        x = np.where(y > self.ys[-1], self.xs[-1] + (y - self.ys[-1]) * hi_slope, x)
        return x


def smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def find_ego_lane(curves: Sequence[LaneCurve], width: float, height: float
                  ) -> Optional[Tuple[int, int, Optional[int]]]:
    """Indices (left, right, right_neighbour) of the boundaries straddling the
    image centre near the bottom of the frame. ``curves`` must be sorted
    left->right. Returns None when the ego lane isn't bracketed."""
    y_probe = 0.9 * height
    cx = width / 2.0
    xs = [float(c.x_at(y_probe)) for c in curves]
    for i in range(len(xs) - 1):
        if xs[i] <= cx <= xs[i + 1]:
            right_nb = i + 2 if i + 2 < len(xs) else None
            return i, i + 1, right_nb
    return None


def _line_intersection(p1, p2, p3, p4):
    d1 = p2 - p1
    d2 = p4 - p3
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    s = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
    return p1 + s * d1


def estimate_horizon(left: LaneCurve, right: LaneCurve, height: float) -> float:
    """Horizon row = vanishing point of the far ends of the ego boundaries."""
    y_top = max(left.y_top, right.y_top)
    y_mid = y_top + 0.25 * (min(left.y_bottom, right.y_bottom) - y_top)
    pl1 = np.array([left.x_at(y_top), y_top])
    pl2 = np.array([left.x_at(y_mid), y_mid])
    pr1 = np.array([right.x_at(y_top), y_top])
    pr2 = np.array([right.x_at(y_mid), y_mid])
    vp = _line_intersection(pl1, pl2, pr1, pr2)
    fallback = y_top - 0.06 * height
    if vp is None or not (0.05 * height < vp[1] < y_top - 1):
        return float(fallback)
    return float(vp[1])


# ---------------------------------------------------------------------------
# Ground model
# ---------------------------------------------------------------------------
@dataclass
class GroundModel:
    """Flat-road camera model recovered from the ego lane.

    y = y_h + K / D      (D = forward distance in metres)
    lane width px = a * (y - y_h)
    """

    y_h: float
    K: float
    a: float
    left: LaneCurve
    right: LaneCurve
    right_nb: Optional[LaneCurve]
    y_detect_top: float
    height: float

    def y_of(self, D):
        return self.y_h + self.K / np.asarray(D, dtype=np.float64)

    def D_of(self, y):
        return self.K / np.maximum(np.asarray(y, dtype=np.float64) - self.y_h, 1e-6)

    def lane_center_x(self, y):
        return 0.5 * (self.left.x_at(y) + self.right.x_at(y))

    def next_lane_center_x(self, y):
        if self.right_nb is not None:
            return 0.5 * (self.right.x_at(y) + self.right_nb.x_at(y))
        return self.lane_center_x(y) + self.a * (np.asarray(y) - self.y_h)

    def project(self, lateral_lanes, D):
        """Ground point -> image. ``lateral_lanes`` is the offset from the ego
        lane centre in lane widths (1.0 = centre of the lane to the right)."""
        y = self.y_of(D)
        c0 = self.lane_center_x(y)
        c1 = self.next_lane_center_x(y)
        return np.stack([c0 + lateral_lanes * (c1 - c0), y], axis=-1)


def build_ground_model(curves: Sequence[LaneCurve], width: int, height: int,
                       horizon_override: Optional[float] = None) -> Optional[GroundModel]:
    ego = find_ego_lane(curves, width, height)
    if ego is None:
        return None
    li, ri, nbi = ego
    left, right = curves[li], curves[ri]
    y_h = horizon_override if horizon_override is not None else estimate_horizon(left, right, height)

    # Lane-width slope a (px of lane width per px below the horizon), least squares
    # through the origin over the rows where both boundaries are detected.
    y0 = max(left.y_top, right.y_top)
    y1 = min(left.y_bottom, right.y_bottom)
    if y1 - y0 < 8:
        return None
    ys = np.linspace(y0, y1, 24)
    w = right.x_at(ys) - left.x_at(ys)
    dy = ys - y_h
    good = (w > 1) & (dy > 1)
    if good.sum() < 4:
        return None
    a = float((w[good] * dy[good]).sum() / (dy[good] ** 2).sum())
    if a <= 0:
        return None

    # Pinhole: lane width px = f*W/D and y - y_h = f*h/D  =>  K = f*h = f*W/a.
    f = (width / 2.0) / np.tan(np.radians(HFOV_DEG) / 2.0)
    K = f * LANE_WIDTH_M / a
    return GroundModel(y_h=y_h, K=K, a=a, left=left, right=right,
                       right_nb=curves[nbi] if nbi is not None else None,
                       y_detect_top=y0, height=float(height))


# ---------------------------------------------------------------------------
# Chevron trail
# ---------------------------------------------------------------------------
def chevron_outline() -> np.ndarray:
    """Chevron polygon in a local road frame (u = metres right, v = metres
    ahead), tip at the front. The arm ends are cut parallel to the direction of
    travel, like a painted road arrow."""
    hw = CHEVRON_WIDTH_M / 2.0
    L = CHEVRON_LENGTH_M
    t = CHEVRON_THICK_M
    return np.array([
        [-hw, 0.0],
        [0.0, L],
        [hw, 0.0],
        [hw, -t],
        [0.0, L - t],
        [-hw, -t],
    ])


@dataclass
class TrailState:
    """What the trail needs to know beyond the current frame's geometry."""

    odometer_m: float = 0.0     # distance travelled; drives the scroll
    merge_amount: float = 0.0   # 0 = stay in lane, 1 = full lane change
    color_mix: float = 0.0      # 0 = cruise colour, 1 = exit colour


def lateral_offset(D, merge_amount: float):
    """Path offset (in lanes) at distance D ahead. Crosses one lane marker."""
    u = (np.asarray(D, dtype=np.float64) - MERGE_START_M) / (MERGE_END_M - MERGE_START_M)
    return merge_amount * smoothstep(u)


def chevron_polygons(gm: GroundModel, state: TrailState
                     ) -> List[Tuple[np.ndarray, float]]:
    """Image-space polygons (and opacities) for every visible chevron,
    farthest first (so nearer chevrons paint over farther ones)."""
    outline = chevron_outline()
    # Whether a lane exists to the right is decided upstream with hysteresis
    # (RightLaneHysteresis); when this one frame misses the neighbour, project()
    # extrapolates it one lane width over instead of snapping the trail back.
    merge = state.merge_amount
    D_far_limit = min(TRAIL_FAR_M, float(gm.D_of(gm.y_detect_top)) * 1.15)
    # Distance seen at the bottom edge of the image: the trail fades in from
    # here, so no half-cut chevron sits at the bottom of the frame.
    D_bottom = float(gm.D_of(gm.height))
    out = []
    # Chevrons are anchored to the road at D = k * stride - odometer, so they
    # move only with the vehicle, never with frame-to-frame fit noise.
    k = np.ceil((D_bottom - CHEVRON_LENGTH_M + state.odometer_m) / CHEVRON_STRIDE_M)
    D = k * CHEVRON_STRIDE_M - state.odometer_m
    while D < D_far_limit:
        s = float(lateral_offset(D, merge))
        ds = float(lateral_offset(D + 0.5, merge) - lateral_offset(D - 0.5, merge))
        theta = np.arctan2(ds * LANE_WIDTH_M, 1.0)  # heading vs. straight ahead
        c, sn = np.cos(theta), np.sin(theta)
        u = outline[:, 0] * c + outline[:, 1] * sn
        v = -outline[:, 0] * sn + outline[:, 1] * c
        lat = s + u / LANE_WIDTH_M
        Dv = np.maximum(D + v, 0.5)
        poly = gm.project(lat, Dv)
        near_fade = smoothstep((D - D_bottom) / NEAR_FADE_M)
        far_fade = 1.0 - smoothstep((D - FADE_FAR_START_M) / (D_far_limit - FADE_FAR_START_M))
        alpha = float(near_fade * far_fade)
        if alpha > 0.01:
            out.append((poly, alpha))
        D += CHEVRON_STRIDE_M
    out.reverse()
    return out


def _mix(c0, c1, t):
    return tuple(float(a + (b - a) * t) for a, b in zip(c0, c1))


def draw_trail(frame_bgr: np.ndarray, gm: GroundModel, state: TrailState) -> np.ndarray:
    """Composite the chevron trail onto ``frame_bgr`` (returns a new image)."""
    h, w = frame_bgr.shape[:2]
    color = _mix(COLOR_CRUISE, COLOR_EXIT, state.color_mix)

    # Alpha mask rendered at SS x resolution, then box-downsampled: clean edges
    # without depending on the driver's anti-aliasing of filled polygons.
    mask = np.zeros((h * SS, w * SS), np.float32)
    for poly, alpha in chevron_polygons(gm, state):
        pts = np.round(poly * SS).astype(np.int32)
        layer = np.zeros_like(mask)
        cv2.fillPoly(layer, [pts], 1.0, lineType=cv2.LINE_8)
        mask = np.maximum(mask, layer * alpha)
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)

    # Soft emissive glow under the decal.
    glow = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(2.0, w / 220.0)) * GLOW_ALPHA
    # Bright leading edge: the part of each chevron's mask that is not covered
    # by the same mask shifted one "edge width" down -- i.e. the far/top rim,
    # which reads like the lit front lip of a painted-on decal.
    edge_px = max(1, int(round(h / 180)))
    shifted = np.zeros_like(mask)
    shifted[edge_px:] = mask[:-edge_px]
    rim = np.clip(mask - shifted, 0, 1)

    img = frame_bgr.astype(np.float32)
    col = np.array(color, np.float32)[None, None, :]
    a_fill = (mask * FILL_ALPHA)[..., None]
    a_glow = glow[..., None]
    img = img * (1 - a_glow * 0.6) + col * a_glow * 0.6
    img = img * (1 - a_fill) + col * a_fill
    rim_a = (rim * 0.75)[..., None]
    img = img * (1 - rim_a) + 255.0 * rim_a
    return np.clip(img, 0, 255).astype(np.uint8)


def draw_lane_lines(frame_bgr: np.ndarray, curves: Sequence[LaneCurve],
                    color=(255, 255, 255), alpha: float = 0.55, thickness: int = 2) -> np.ndarray:
    """Thin translucent lane-boundary curves (the model's detections)."""
    layer = frame_bgr.copy()
    for c in curves:
        pts = np.stack([c.xs, c.ys], axis=1)
        cv2.polylines(layer, [np.round(pts * 4).astype(np.int32)], False, color,
                      thickness, lineType=cv2.LINE_AA, shift=2)
    return cv2.addWeighted(layer, alpha, frame_bgr, 1 - alpha, 0)


# ---------------------------------------------------------------------------
# Merge gating (mirror of updateHasRightLaneHysteresis() in pwa/app.js)
# ---------------------------------------------------------------------------
@dataclass
class RightLaneHysteresis:
    """``stable`` flips only after ``frames`` consecutive identical readings, so a
    one-frame miss (or a one-frame phantom lane) can't start or cancel a merge.
    The trail never crosses into a lane unless this says the lane is there."""

    frames: int = 5
    stable: bool = False
    history: List[bool] = field(default_factory=list)

    def update(self, has_right_lane: bool) -> bool:
        self.history.append(bool(has_right_lane))
        self.history = self.history[-self.frames:]
        if len(self.history) == self.frames and len(set(self.history)) == 1:
            self.stable = self.history[0]
        return self.stable


# ---------------------------------------------------------------------------
# Temporal smoothing (mirror of smoothCurves() in pwa/app.js)
# ---------------------------------------------------------------------------
@dataclass
class CurveSmoother:
    alpha: float = 0.5        # weight on the previous smoothed value
    match_px: float = 25.0    # max bottom-x gap to treat two curves as the same lane
    prev: Optional[List[np.ndarray]] = field(default=None)

    def reset(self):
        self.prev = None

    def __call__(self, curves: Sequence[np.ndarray]) -> List[np.ndarray]:
        curves = [np.asarray(c, dtype=np.float64) for c in curves]
        if self.prev is None:
            self.prev = [c.copy() for c in curves]
            return curves
        out = []
        for c in curves:
            best, best_d = None, self.match_px
            for p in self.prev:
                d = abs(p[-1, 0] - c[-1, 0])
                if d < best_d:
                    best, best_d = p, d
            out.append(c.copy() if best is None else self.alpha * best + (1 - self.alpha) * c)
        self.prev = [c.copy() for c in out]
        return out
