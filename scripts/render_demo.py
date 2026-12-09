"""Render the README demo (GIF + MP4) from real model output.

Runs the trained lane model on a sequence of TuSimple clips, smooths the
detections the same way the PWA does, and draws the ground-plane chevron trail
(lane_detection/visualization/guidance_overlay.py) plus the PWA's exit banner.

The story it tells: cruising in-lane while an exit is announced, then -- once the
exit is within the 0.2 mi trigger distance -- the trail swings across one lane
marker into the lane on the right.

    python scripts/render_demo.py \
        --data-root C:/path/to/tusimple \
        --checkpoint lane_detection/trained_models/rowcls_robust/weights.pth

Clips are TuSimple test_set folders (20 frames at 20 fps each). Every clip
starts the curve smoother afresh, since a new clip means a new scene.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lane_detection.inference import LaneDetector  # noqa: E402
from lane_detection.visualization import guidance_overlay as go  # noqa: E402

# Clips (relative to TUSimple/test_set/clips) in story order. Picked from 160
# random 4-lane test clips as the ones where the model's ego lane is most stable
# frame to frame, with a lane to the right and open road ahead.
DEFAULT_CLIPS = [
    "0530/1492626827747337449_0",
    "0601/1494453681523893685",
    "0601/1495485287519657936",
    "0601/1495485283521533944",
    "0601/1495485059619547037",
    "0601/1494453473615115896",
]
EXIT_CLIP_INDEX = 3          # the exit trigger fires at the start of this clip
FPS = 20                     # TuSimple capture rate
SPEED_MPS = 27.0             # ~60 mph; drives the trail scroll
CROSSFADE = 4                # frames of dissolve between clips

# Banner countdown (simulated): START -> TRIGGER mi over the cruise clips, then
# TRIGGER -> END mi while merging. Compressed in time so it reads in a few seconds.
START_DISTANCE_MI = 0.8
TRIGGER_DISTANCE_MI = 0.2    # the PWA's MERGE_TRIGGER_MI
END_DISTANCE_MI = 0.1


def banner_distance(k: int, trigger: int, total: int) -> float:
    if k < trigger:
        return START_DISTANCE_MI + (TRIGGER_DISTANCE_MI - START_DISTANCE_MI) * k / max(trigger, 1)
    return TRIGGER_DISTANCE_MI + (END_DISTANCE_MI - TRIGGER_DISTANCE_MI) * (k - trigger) / max(total - trigger - 1, 1)


@dataclass
class Frame:
    image: np.ndarray
    clip: int


def font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    import matplotlib
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", name)
    return ImageFont.truetype(path, size)


def draw_banner(img_bgr: np.ndarray, distance_mi: float, pending: float, scale: float) -> np.ndarray:
    """The PWA's exit banner: dark pill while announcing, green once pending."""
    im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f_big = font(int(17 * scale))
    f_small = font(int(12 * scale), bold=False)

    label = "EXIT 23B"
    dist = f"{distance_mi:.1f} mi"
    sub = "Keep right" if pending > 0.5 else "Santa Clara St"
    w_label = d.textlength(label + "  ", font=f_big)
    w_dist = d.textlength(dist, font=f_big)
    w_sub = d.textlength(sub, font=f_small)
    pad = 14 * scale
    box_w = max(w_label + w_dist, w_sub) + 2 * pad
    box_h = 50 * scale
    x0 = (im.width - box_w) / 2
    y0 = 14 * scale

    dark = np.array([20, 22, 32, 205], float)
    green = np.array([80, 220, 120, 235], float)
    bg = tuple(int(v) for v in dark + (green - dark) * pending)
    d.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=12 * scale, fill=bg)

    ink_label = tuple(int(v) for v in np.array([80, 220, 120]) * (1 - pending) + np.array([11, 26, 16]) * pending)
    ink = tuple(int(v) for v in np.array([238, 238, 238]) * (1 - pending) + np.array([11, 26, 16]) * pending)
    d.text((x0 + pad, y0 + 8 * scale), label, font=f_big, fill=ink_label)
    d.text((x0 + pad + w_label, y0 + 8 * scale), dist, font=f_big, fill=ink)
    d.text((x0 + pad, y0 + 30 * scale), sub, font=f_small, fill=ink + (220,))
    out = Image.alpha_composite(im, layer).convert("RGB")
    return cv2.cvtColor(np.asarray(out), cv2.COLOR_RGB2BGR)


def draw_caption(img_bgr: np.ndarray, text: str, scale: float) -> np.ndarray:
    im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f = font(int(11 * scale), bold=False)
    tw = d.textlength(text, font=f)
    x, y = 10 * scale, im.height - 24 * scale
    d.rounded_rectangle([x - 6 * scale, y - 4 * scale, x + tw + 6 * scale, y + 16 * scale],
                        radius=6 * scale, fill=(20, 22, 32, 150))
    d.text((x, y), text, font=f, fill=(230, 230, 230, 230))
    out = Image.alpha_composite(im, layer).convert("RGB")
    return cv2.cvtColor(np.asarray(out), cv2.COLOR_RGB2BGR)


def render(args) -> list[np.ndarray]:
    detector = LaneDetector(args.checkpoint)
    if not detector.loaded:
        sys.exit(f"checkpoint not found: {args.checkpoint}")
    W, H = args.width, args.width * 9 // 16
    sx, sy = W / detector.infer_width, H / detector.infer_height
    scale = W / 640.0

    clips_root = os.path.join(args.data_root, "TUSimple", "test_set", "clips")
    smoother = go.CurveSmoother(alpha=0.5, match_px=25.0 * sx)
    state = go.TrailState()
    right_lane = go.RightLaneHysteresis()
    horizon_ema = None
    prev_last_raw = None
    frames: list[Frame] = []
    total = len(args.clips) * 20
    dt = 1.0 / FPS
    trigger_frame = args.exit_clip * 20
    k = 0
    for ci, clip in enumerate(args.clips):
        smoother.reset()
        horizon_ema = None
        for i in range(1, 21):
            path = os.path.join(clips_root, clip, f"{i}.jpg")
            src = cv2.imread(path)
            if src is None:
                sys.exit(f"missing frame: {path}")
            curves, _ = detector(src)
            curves = [np.array(c) * [sx, sy] for c in curves]
            curves = smoother(curves)
            raw = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA)
            img = raw
            # Scene cut: dissolve the *camera image* from the previous clip, then
            # draw a single overlay on top (dissolving rendered frames would
            # show two trails at once).
            if prev_last_raw is not None and i <= CROSSFADE:
                a = i / (CROSSFADE + 1)
                img = cv2.addWeighted(prev_last_raw, 1 - a, raw, a, 0)
            if i == 20:
                prev_last_raw = raw

            lane_curves = [go.LaneCurve(c) for c in curves]
            gm = go.build_ground_model(lane_curves, W, H)
            if gm is not None:
                horizon_ema = gm.y_h if horizon_ema is None else 0.7 * horizon_ema + 0.3 * gm.y_h
                gm = go.build_ground_model(lane_curves, W, H, horizon_override=horizon_ema)
            has_right = right_lane.update(gm is not None and gm.right_nb is not None)

            # Exit timeline: the merge engages at the trigger frame -- and only
            # while a right-hand lane is stably detected -- and swings in over
            # MERGE_RAMP_FRAMES, exactly like the PWA.
            distance_mi = banner_distance(k, trigger_frame, total)
            pending = k >= trigger_frame
            ramp = 1.0 / go.MERGE_RAMP_FRAMES
            target = 1.0 if pending and has_right else 0.0
            state.merge_amount += np.clip(target - state.merge_amount, -ramp, ramp)
            color_target = 1.0 if pending else 0.0
            state.color_mix += np.clip(color_target - state.color_mix, -ramp, ramp)
            state.odometer_m += SPEED_MPS * dt
            if not args.no_lanes and gm is not None:
                # Like the PWA's curves mode: only the boundaries the guidance uses.
                shown = [gm.left, gm.right] + ([gm.right_nb] if gm.right_nb is not None else [])
                img = go.draw_lane_lines(img, shown, alpha=0.45, thickness=max(1, round(1.5 * scale)))
            if gm is not None:
                img = go.draw_trail(img, gm, state)
            img = draw_banner(img, max(distance_mi, 0.0), 1.0 if pending else 0.0, scale)
            img = draw_caption(img, "ResNet-18 row classifier \u00b7 256\u00d7144 input \u00b7 TuSimple test set", scale)
            frames.append(Frame(img, ci))
            k += 1
            print(f"\r[render] {k}/{total}", end="", flush=True)
    print()

    return [f.image for f in frames]


def find_ffmpeg() -> str | None:
    """Prefer the modern ffmpeg bundled with imageio-ffmpeg (palettegen needs
    ffmpeg >= 2.6); fall back to whatever is on PATH."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return shutil.which("ffmpeg")


def write_outputs(frames: list[np.ndarray], gif_path: str, mp4_path: str | None,
                  gif_width: int = 520, gif_colors: int = 112):
    tmp = tempfile.mkdtemp(prefix="pv_render_")
    try:
        for i, f in enumerate(frames):
            cv2.imwrite(os.path.join(tmp, f"{i:04d}.png"), f)
        ffmpeg = find_ffmpeg()
        pattern = os.path.join(tmp, "%04d.png")
        if ffmpeg:
            # Ordered (Bayer) dithering compresses far better than error diffusion
            # on footage where the whole frame moves; the MP4 is the full-quality copy.
            gif_filter = (f"scale={gif_width}:-1:flags=lanczos,split[a][b];"
                          f"[a]palettegen=max_colors={gif_colors}:stats_mode=diff[p];"
                          "[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle")
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", pattern,
                            "-vf", gif_filter, "-loop", "0", gif_path], check=True)
            if mp4_path:
                subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", pattern,
                                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                                "-movflags", "+faststart", mp4_path], check=True)
        else:
            ims = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
            ims[0].save(gif_path, save_all=True, append_images=ims[1:], duration=1000 // FPS, loop=0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"[render] wrote {gif_path} ({os.path.getsize(gif_path) / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=os.getenv("PATHVISION_DATA_ROOT", "datasets/tusimple"))
    ap.add_argument("--checkpoint", default="lane_detection/trained_models/rowcls_robust/weights.pth")
    ap.add_argument("--clips", nargs="+", default=DEFAULT_CLIPS)
    ap.add_argument("--exit-clip", type=int, default=EXIT_CLIP_INDEX)
    ap.add_argument("--width", type=int, default=640, help="render / MP4 width")
    ap.add_argument("--gif-width", type=int, default=520)
    ap.add_argument("--gif-colors", type=int, default=112)
    ap.add_argument("--no-lanes", action="store_true", help="hide the detected lane lines")
    ap.add_argument("--gif", default="docs/media/demo.gif")
    ap.add_argument("--mp4", default="docs/media/demo.mp4")
    ap.add_argument("--frames-dir", help="also dump individual PNG frames here (for review)")
    args = ap.parse_args()

    frames = render(args)
    if args.frames_dir:
        os.makedirs(args.frames_dir, exist_ok=True)
        for i, f in enumerate(frames):
            cv2.imwrite(os.path.join(args.frames_dir, f"{i:04d}.png"), f)
    os.makedirs(os.path.dirname(args.gif) or ".", exist_ok=True)
    write_outputs(frames, args.gif, args.mp4, args.gif_width, args.gif_colors)


if __name__ == "__main__":
    main()
