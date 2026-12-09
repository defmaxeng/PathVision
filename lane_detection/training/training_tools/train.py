import os
import json
import time
import math
import cv2
import torch
from torchvision import transforms
import random
import numpy as np
from concurrent.futures import ThreadPoolExecutor

# ImageNet mean/std -- the torchvision resnet18 backbone is pretrained expecting
# inputs normalized this way (see pytorch_architectures/resnet18.py). Must be
# applied identically at inference time (backend/main.py) or the served model
# sees a different input distribution than it trained on.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

from lane_detection.training.training_tools.bezier_loss import bezier_loss

# TuSimple images are always 1280x720; some label files (0531/0601) annotate 56
# h_samples rows (y=160..710) while others (0313) only annotate 48 (y=240..710).
# Lane_Visual's h_samples generation assumes the 240..710/48-row grid, so every
# label gets cropped to its last `out_cols`-many rows, which is exactly that
# range regardless of which grid it started from.
IMG_WIDTH = 1280
OUT_ROWS = 48
OUT_COLS = 4

# Resolution training runs at. Must match the backend's LANE_INFER_WIDTH/HEIGHT
# (backend/main.py) since Lane_Visual interprets the model's output x-values as
# pixel coordinates in whatever resolution it's told inference ran at.
TRAIN_WIDTH = 256
TRAIN_HEIGHT = 144

# Threads that decode/augment training batches ahead of the GPU.
LOADER_THREADS = int(os.getenv("PATHVISION_LOADER_THREADS", "8"))


def load_tusimple_line(json_line, images_dir, out_rows=OUT_ROWS, out_cols=OUT_COLS, width_scale=1.0):
    """Parses one TuSimple label line into (raw_image_path, lanes) with a fixed
    (out_cols, out_rows) shape, since a raw label row can have anywhere from 2 to
    6 lane lines and 48 or 56 h_samples depending on which label file it came from.

    `width_scale` rescales lane x-coordinates (leaving the -2 missing-value sentinel
    untouched) to match a resized training image, e.g. TRAIN_WIDTH / IMG_WIDTH."""
    loaded_line = json.loads(json_line)
    raw_image_path = os.path.join(images_dir, loaded_line["raw_file"])

    lanes = [lane[-out_rows:] for lane in loaded_line["lanes"]]

    if len(lanes) > out_cols:
        def bottom_x(lane):
            valid = [x for x in lane if x != -2]
            return valid[-1] if valid else float("inf")

        center = IMG_WIDTH / 2
        lanes = sorted(lanes, key=lambda lane: abs(bottom_x(lane) - center))[:out_cols]
        lanes = sorted(lanes, key=bottom_x)
    elif len(lanes) < out_cols:
        lanes = lanes + [[-2] * out_rows] * (out_cols - len(lanes))

    if width_scale != 1.0:
        lanes = [[x * width_scale if x != -2 else x for x in lane] for lane in lanes]

    return raw_image_path, lanes


# Stochastic Gradient Descent
def sgd(model, json_file_path, criterion, optimizer, epochs, images_dir, base_dir, print_every=50):
    # Checks that GPU is functional
    print("CUDA available:", torch.cuda.is_available())
    print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU detected")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device) # put the model in the gpu

    # Put the model in training mode
    model.train()

    # Define preprocessing to turn image into the tensor
    preprocess = transforms.Compose([
            transforms.ToPILImage(), # (H, W, RGB)
            transforms.ToTensor(), # RGB, H, W, pixel values normalized [0, 1]
    ])                

    # Read the lines of the json file
    with open(json_file_path, 'r') as f:
        lines = f.readlines()

    # Start Writing
    with open(f"{base_dir}/loss.txt", "w") as f:
        for epoch_num in range(epochs):
            epoch_loss = 0.0  # keep track of epoch_loss
            num_images = 0
            for index, json_line in enumerate(lines):
                num_images += 1
                # 1. Load in the raw image and lanes
                raw_image_path, lanes = load_tusimple_line(json_line, images_dir)
                raw_image = cv2.imread(raw_image_path) # in BGR rn
                raw_image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB)

                # 2. Convert to tensor: raw_img, label lanes, mask
                image_tensor = preprocess(raw_image).unsqueeze(0).to(device) # Preprocesses, 1, RGB, h, w -> Pytorch expects the number in front -> batch size
                lanes_tensor = torch.tensor(lanes, dtype=torch.float32)
                mask_tensor = (lanes_tensor != -2).float()
                lanes_tensor[lanes_tensor == -2] = 0.0

                # 3. Move image, label lanes, and mask to the gpu
                image_tensor.to(device)
                lanes_tensor = lanes_tensor.to(device)
                mask_tensor = mask_tensor.to(device)
                
                # 4. Run the network -> 5 steps
                optimizer.zero_grad(set_to_none=True)                                   # 1. Clear the Gradient
                outputs = model(image_tensor)                                           # 2. For-Prop
                loss = criterion(outputs, lanes_tensor.unsqueeze(0), mask_tensor.unsqueeze(0)) # 3. Calculate Loss
                loss.backward()                                                         # 4. Back-Prop
                optimizer.step()                                                        # 5. Gradient Descent

                # 5. Print out average loss regularly
                epoch_loss += loss.item() # loss.item() is the loss per image, add to total epoch loss
                if (index + 1) % print_every == 0:
                    with torch.no_grad():
                        avg_loss = epoch_loss / num_images
                        epoch_loss = 0
                        num_images = 1
                        print(f"Epoch [{epoch_num+1}/{epochs}], Image [{index+1}], Avg Loss: {avg_loss:.4f}")

            # Save output
            f.write(f"Epoch [{epoch_num+1}/{epochs}], Image [{index+1}], Avg Loss: {avg_loss:.4f}\n")

            # Save Network, will keep overwriting till the end
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                
            }, f"{base_dir}/weights.pth")


def eval_cubic_bezier(P, num_samples=100):
    """
    P: (4,2) array of control points [[x0,y0],[x1,y1],[x2,y2],[x3,y3]] in pixels
    returns: (num_samples,2) sampled points along the curve
    """
    t = np.linspace(0.0, 1.0, num_samples).reshape(-1, 1)
    B0 = (1 - t) ** 3
    B1 = 3 * (1 - t) ** 2 * t
    B2 = 3 * (1 - t) * (t ** 2)
    B3 = t ** 3
    # shape: (num_samples, 1) @ (1, 2) broadcasts to (num_samples, 2)
    pts = B0 * P[0] + B1 * P[1] + B2 * P[2] + B3 * P[3]
    return pts

def eval_quadratic_bezier(P, num_samples=100):
    """
    P: (3,2) array of control points [[x0,y0],[x1,y1],[x2,y2]] in pixels
    returns: (num_samples,2) sampled points along the quadratic curve
    """
    t = np.linspace(0.0, 1.0, num_samples).reshape(-1, 1)
    B0 = (1 - t) ** 2
    B1 = 2 * (1 - t) * t
    B2 = t ** 2
    pts = B0 * P[0] + B1 * P[1] + B2 * P[2]
    return pts


def _build_batch(raw_image_path_list, lanes_label_list, preprocess, device):
    """Read+resize images and assemble the (image, label, mask) batch tensors on `device`."""
    input_batch_imgs = [
        preprocess(cv2.resize(cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB), (TRAIN_WIDTH, TRAIN_HEIGHT)))
        for image_path in raw_image_path_list
    ]

    lanes_label_tensor_list = []
    mask_tensor_list = []
    for lanes in lanes_label_list:
        lanes_tensor = torch.tensor(lanes, dtype=torch.float32)
        mask_tensor = (lanes_tensor != -2).float()
        lanes_tensor[lanes_tensor == -2] = 0.0
        # Normalize valid lane x-coords from [0, TRAIN_WIDTH] pixels to [0, 1].
        # This must happen AFTER the mask is built and the -2 sentinels are zeroed
        # (dividing -2 would break the `!= -2` mask check). The model now regresses
        # x/width in [0,1], so any consumer of its output must multiply back by the
        # inference width to recover pixels (see backend/main.py).
        lanes_tensor = lanes_tensor / TRAIN_WIDTH
        lanes_label_tensor_list.append(lanes_tensor)
        mask_tensor_list.append(mask_tensor)

    input_batch_tensor = torch.stack(input_batch_imgs, dim=0).to(device)
    lanes_label_batch_tensor = torch.stack(lanes_label_tensor_list, dim=0).to(device)
    mask_batch_tensor = torch.stack(mask_tensor_list, dim=0).to(device)
    return input_batch_tensor, lanes_label_batch_tensor, mask_batch_tensor


def _evaluate(model, val_lines, preprocess, width_scale, images_dir, batch_size, device):
    """Mean per-image masked-MSE over the held-out val set (same metric as the
    per-batch train log). Runs in eval/no-grad mode and restores train mode after."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    raw_image_path_list = []
    lanes_label_list = []
    with torch.no_grad():
        for json_line in val_lines:
            raw_image_path, lanes = load_tusimple_line(json_line, images_dir, width_scale=width_scale)
            raw_image_path_list.append(raw_image_path)
            lanes_label_list.append(lanes)
            if len(raw_image_path_list) >= batch_size:
                imgs, labels_t, mask_t = _build_batch(raw_image_path_list, lanes_label_list, preprocess, device)
                outputs = model(imgs)
                loss = (((outputs - labels_t) ** 2 * mask_t).sum() / imgs.size(0)).item()
                total_loss += loss
                num_batches += 1
                raw_image_path_list = []
                lanes_label_list = []
    model.train()
    return total_loss / max(num_batches, 1)


# Mini_Batch Gradient Descent
def mbgd(model, train_lines, criterion, optimizer, epochs, images_dir, base_dir, batch_size=16, val_lines=None):
    print("[train] Loading model...", flush=True)
    print("CUDA available:", torch.cuda.is_available(), flush=True)
    print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU detected", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device) # put the model in the gpu
    # Put the model in training mode
    model.train()
    print("[train] Model loaded and in training mode.", flush=True)

    # Define preprocessing to turn image into the tensor. Normalize with ImageNet
    # stats to match the pretrained backbone (and backend/main.py at inference).
    preprocess = transforms.Compose([
            transforms.ToPILImage(), # (H, W, RGB)
            transforms.ToTensor(), # RGB, H, W, pixel values normalized [0, 1]
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    # Lane label x-coordinates are in the raw 1280-wide TuSimple pixel space;
    # rescale them to match the resized training image (see TRAIN_WIDTH/HEIGHT).
    width_scale = TRAIN_WIDTH / IMG_WIDTH

    lines = list(train_lines)
    val_lines = list(val_lines) if val_lines is not None else []
    print(f"[train] {len(lines)} train / {len(val_lines)} val samples. Training at {TRAIN_WIDTH}x{TRAIN_HEIGHT}.", flush=True)

    # Start Writing
    with open(f"{base_dir}/loss.txt", "w") as f:
        for epoch_num in range(epochs):
            epoch_start = time.time()
            print(f"[train] Starting epoch {epoch_num+1}/{epochs}...", flush=True)
            random.shuffle(lines)
            epoch_loss = 0.0  # keep track of epoch_loss
            num_batches = 0
            max_grad_norm = 0.0  # largest pre-clip grad norm seen this epoch


            # Lists for Batch Creation -> Mask list is created using the lane_label_list
            raw_image_path_list = []
            lanes_label_list = []


            for index, json_line in enumerate(lines):
                # Load in the raw image and lanes
                raw_image_path, lanes = load_tusimple_line(json_line, images_dir, width_scale=width_scale)

                # Append image, label_lanes, and mask to lists for batch creation
                raw_image_path_list.append(raw_image_path)
                lanes_label_list.append(lanes)


                if len(raw_image_path_list) >= batch_size:

                    # a-b. Read/resize images and stack the (image, label, mask) batch on device
                    input_batch_tensor, lanes_label_batch_tensor, mask_batch_tensor = _build_batch(
                        raw_image_path_list, lanes_label_list, preprocess, device
                    )

                    lanes_label_list = []
                    raw_image_path_list = []

                    # c. Run the network
                    optimizer.zero_grad(set_to_none=True)                                           # 1. Clear the Gradient
                    outputs = model(input_batch_tensor) # (b, out_rows, out_cols)                                            # 2. For-Prop
                    loss = criterion(outputs, lanes_label_batch_tensor, mask_batch_tensor)          # 3. Calculate Loss
                    loss.backward()                                                                 # 4. Back-Prop
                    # Clip gradients; clip_grad_norm_ returns the *pre-clip* total
                    # norm, our exploding-gradient tripwire.
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0))
                    max_grad_norm = max(max_grad_norm, grad_norm)
                    optimizer.step()                                                                # 5. Gradient Descent

                    # d. Print average loss per image in the batch (not criterion's
                    # per-valid-point average, and not accumulated across batches)
                    with torch.no_grad():
                        avg_loss_per_image = (((outputs - lanes_label_batch_tensor) ** 2 * mask_batch_tensor).sum() / input_batch_tensor.size(0)).item()

                    num_batches += 1
                    ts = time.strftime("%H:%M:%S")
                    print(f"[{ts}] Epoch [{epoch_num+1}/{epochs}], Batch {num_batches}, Avg loss/image: {avg_loss_per_image:.4f}, grad_norm: {grad_norm:.2f}", flush=True)
                    if not math.isfinite(avg_loss_per_image) or not math.isfinite(grad_norm):
                        print(f"[train][ALERT] non-finite value detected (loss={avg_loss_per_image}, grad_norm={grad_norm}) at epoch {epoch_num+1} batch {num_batches}", flush=True)
                    epoch_loss += avg_loss_per_image




            avg_loss = epoch_loss / max(num_batches, 1)
            val_loss = _evaluate(model, val_lines, preprocess, width_scale, images_dir, batch_size, device) if val_lines else None
            elapsed = time.time() - epoch_start
            val_str = f", Val loss/image: {val_loss:.4f}" if val_loss is not None else ""
            print(f"[train] Epoch [{epoch_num+1}/{epochs}] complete in {elapsed:.1f}s. Train loss/image: {avg_loss:.4f}{val_str}, max grad_norm: {max_grad_norm:.2f}", flush=True)

            # Save output
            file_val_str = f", Val Loss: {val_loss:.4f}" if val_loss is not None else ""
            f.write(f"Epoch [{epoch_num+1}/{epochs}], Train Loss: {avg_loss:.4f}{file_val_str}, Max Grad Norm: {max_grad_norm:.2f}\n")
            f.flush()

            # Save Network, will keep overwriting till the end
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),

            }, f"{base_dir}/weights.pth")
            print(f"[train] Saved checkpoint to {base_dir}/weights.pth", flush=True)


# ---------------------------------------------------------------------------
# Row-wise classification training (UFLD-style head, see resnet18_rowcls.py)
# ---------------------------------------------------------------------------

def _rowcls_targets(lanes_norm, mask, griding):
    """Turn normalized-x labels + present-mask into per-(lane,row) class indices.

    Present rows -> location bin in [0, griding-1]; absent rows -> class `griding`
    (the "no lane here" class). Shapes: lanes_norm/mask (B, lanes, rows) ->
    targets (B, lanes, rows) long.
    """
    bins = torch.clamp((lanes_norm * griding).long(), 0, griding - 1)
    absent = torch.full_like(bins, griding)
    return torch.where(mask.bool(), bins, absent)


def _evaluate_rowcls(model, val_lines, preprocess, width_scale, images_dir,
                     batch_size, device, griding, criterion):
    """Mean CE over the val set + decoded RMS-pixel error on present GT rows."""
    model.eval()
    total_ce = 0.0
    num_batches = 0
    sq_err = 0.0
    n_pts = 0
    raw_image_path_list = []
    lanes_label_list = []
    with torch.no_grad():
        for json_line in val_lines:
            raw_image_path, lanes = load_tusimple_line(json_line, images_dir, width_scale=width_scale)
            raw_image_path_list.append(raw_image_path)
            lanes_label_list.append(lanes)
            if len(raw_image_path_list) >= batch_size:
                imgs, lanes_norm, mask = _build_batch(raw_image_path_list, lanes_label_list, preprocess, device)
                logits = model(imgs)["row_logits"]
                targets = _rowcls_targets(lanes_norm, mask, griding)
                ce = criterion(logits.reshape(-1, griding + 1), targets.reshape(-1))
                total_ce += ce.item()
                num_batches += 1
                # Decoded per-point pixel error on present (GT) rows.
                x_norm, _ = model.decode(logits)
                err_px = (x_norm - lanes_norm) * mask * TRAIN_WIDTH
                sq_err += float((err_px ** 2).sum().item())
                n_pts += int(mask.sum().item())
                raw_image_path_list = []
                lanes_label_list = []
    model.train()
    val_ce = total_ce / max(num_batches, 1)
    val_rms = math.sqrt(sq_err / max(n_pts, 1))
    return val_ce, val_rms


def _sample_homography(w, h, strength=1.0):
    """Random homography modeling how a highway scene lands in the phone frame when
    the camera isn't aimed dead-center on the vanishing point: dominated by a 2D
    *translation + scale* (the whole scene slides/zooms within the frame), plus a
    small roll (phone not held level) and a mild keystone (phone not perfectly
    parallel to the screen). This is deliberately the pan/zoom case, NOT a large
    camera rotation that would re-project the road's own perspective.

    `strength` in [0,1] scales the magnitude. Returns the 3x3 forward transform
    (src->dst), usable by both cv2.warpPerspective (image) and
    cv2.perspectiveTransform (label points)."""
    # Translation: shift the whole scene within the frame. Ranges are capped at
    # ~35%/30% -- past that the BORDER_REPLICATE fill (see _geometric_augment_pair)
    # smears the edge pixels across most of the frame, an artifact that never
    # appears in reality; a bigger pan wants a non-road border fill instead.
    tx = random.uniform(-0.35, 0.35) * strength * w
    ty = random.uniform(-0.30, 0.30) * strength * h
    # Scale (zoom in/out) about the frame center; biased toward zoom-OUT so the
    # scene can occupy less of the frame (phone held back from the screen).
    s = 1.0 + random.uniform(-0.35, 0.30) * strength     # 0.65 .. 1.30
    # Roll: small in-plane rotation.
    angle = random.uniform(-6.0, 6.0) * strength
    cx, cy = w / 2.0, h / 2.0
    R = cv2.getRotationMatrix2D((cx, cy), angle, s)          # scale+rotation, (2,3)
    H_sim = np.vstack([R, [0.0, 0.0, 1.0]])
    H_sim[0, 2] += tx
    H_sim[1, 2] += ty
    # Mild keystone: small independent corner jitter (phone not parallel to screen).
    jk = 0.03 * strength
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + np.float32([[random.uniform(-jk, jk) * w, random.uniform(-jk, jk) * h]
                            for _ in range(4)])
    H_key = cv2.getPerspectiveTransform(src, dst)
    return (H_key @ H_sim).astype(np.float32)


def _geometric_augment_pair(img_rgb, lanes, out_rows, strength=1.0):
    """Simulate the highway scene landing off-center in the frame (2D pan + zoom,
    small roll/keystone -- see _sample_homography) by warping the image and
    re-projecting the lane labels onto the SAME fixed h_samples row grid the model
    predicts on.

    This is what teaches the model not to assume the vanishing point sits dead
    center: after the warp the scene (and its VP) slides/zooms within the frame,
    but the labels stay on the fixed rows so the row-classifier contract is
    preserved. Lanes that pan/zoom off the frame -- or above the fixed grid's top
    row (y~=48px in 256x144) -- simply become 'absent' on the rows they leave.
    """
    h, w = img_rgb.shape[:2]
    H = _sample_homography(w, h, strength)
    warped = cv2.warpPerspective(img_rgb, H, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # Fixed row y-pixels -- the single source of truth shared with training/infer.
    y_px = _row_y_norm(out_rows, "cpu").numpy() * TRAIN_HEIGHT

    new_lanes = []
    for lane in lanes:
        xs = np.array(lane, dtype=np.float32)
        present = xs != -2
        if int(present.sum()) < 2:                     # need >=2 points to re-sample
            new_lanes.append([-2] * out_rows)
            continue
        pts = np.stack([xs[present], y_px[present]], axis=-1).reshape(-1, 1, 2)
        wpts = cv2.perspectiveTransform(pts.astype(np.float32), H).reshape(-1, 2)
        # Re-sample the warped polyline onto the fixed rows (interp x' at each row y).
        order = np.argsort(wpts[:, 1])
        wy = wpts[order, 1]
        wx = wpts[order, 0]
        new_lane = []
        for y in y_px:
            if y < wy[0] or y > wy[-1]:                 # row outside warped lane span
                new_lane.append(-2.0)
                continue
            x = float(np.interp(y, wy, wx))
            new_lane.append(x if 0 <= x < w else -2.0)  # off-frame -> absent
        new_lanes.append(new_lane)

    # Re-sort present lanes left->right by bottom x and re-pad absent slots -- same
    # canonical slot convention as _augment_pair / load_tusimple_line.
    def bottom_x(lane):
        vs = [x for x in lane if x != -2]
        return vs[-1] if vs else float("inf")

    present_lanes = [l for l in new_lanes if any(x != -2 for x in l)]
    present_lanes.sort(key=bottom_x)
    pad = [[-2] * out_rows for _ in range(len(lanes) - len(present_lanes))]
    return warped, present_lanes + pad


def _augment_pair(img_rgb, lanes, out_rows):
    """Train-only augmentation applied jointly to image + labels (256-px space).

    - Photometric: random brightness/contrast (safe, no geometry change).
    - Horizontal flip: mirror x, then RE-SORT present lanes left-to-right and
      re-pad absent slots at the end, so a flipped sample lands in the exact same
      canonical slot convention `load_tusimple_line` produces (padding at the end,
      lanes ordered by bottom x). Without the re-sort, flipping would put padding
      in slot 0 and scramble the model's slot assignment.

    No vertical/horizontal translation: the labels live on a fixed h_samples row
    grid, so a y-shift would break the row correspondence.
    """
    if random.random() < 0.7:
        alpha = random.uniform(0.7, 1.3)      # contrast/gain
        beta = random.uniform(-20, 20)        # brightness offset
        img_rgb = np.clip(img_rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    if random.random() < 0.5:
        img_rgb = img_rgb[:, ::-1, :].copy()
        W = TRAIN_WIDTH
        mirrored = [[min(max(W - 1 - x, 0), W - 1) if x != -2 else -2 for x in lane]
                    for lane in lanes]

        def bottom_x(lane):
            vs = [x for x in lane if x != -2]
            return vs[-1] if vs else float("inf")

        present = [l for l in mirrored if any(x != -2 for x in l)]
        present.sort(key=bottom_x)
        pad = [[-2] * out_rows for _ in range(len(lanes) - len(present))]
        lanes = present + pad
    return img_rgb, lanes


def _build_batch_rowcls(paths, labels, preprocess, device, augment, out_rows,
                        geom_prob=0.6, geom_strength=1.0):
    """Like `_build_batch` but with optional train-time augmentation. Returns
    (imgs, lanes_norm∈[0,1], mask). Kept separate so the regression `_build_batch`
    is untouched. When augmenting, a random homography warp (pan/tilt/roll) is
    applied with probability `geom_prob` *before* the photometric+flip augment, so
    the model learns off-center vanishing points."""
    imgs, lane_list, mask_list = [], [], []
    for p, lanes in zip(paths, labels):
        img = cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (TRAIN_WIDTH, TRAIN_HEIGHT))
        if augment:
            if random.random() < geom_prob:
                img, lanes = _geometric_augment_pair(img, lanes, out_rows, strength=geom_strength)
            img, lanes = _augment_pair(img, lanes, out_rows)
        imgs.append(preprocess(img))
        lt = torch.tensor(lanes, dtype=torch.float32)
        mt = (lt != -2).float()
        lt[lt == -2] = 0.0
        lt = lt / TRAIN_WIDTH
        lane_list.append(lt)
        mask_list.append(mt)
    return (torch.stack(imgs).to(device),
            torch.stack(lane_list).to(device),
            torch.stack(mask_list).to(device))


def mbgd_rowcls(model, train_lines, optimizer, epochs, images_dir, base_dir,
                batch_size=32, val_lines=None, griding=100, aux_weight=0.1,
                augment=True, geom_prob=0.6, geom_strength=1.0):
    """Mini-batch training for the row-wise classification head.

    Loss = cross-entropy over (griding+1) classes per (lane,row) + a small L1
    aux term between the soft-argmax expected x and the GT x on present rows
    (encourages sub-bin localization). Mirrors `mbgd`'s batching/logging.
    """
    print("[rowcls] Loading model...", flush=True)
    print("CUDA available:", torch.cuda.is_available(), flush=True)
    print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU detected", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    criterion = torch.nn.CrossEntropyLoss()

    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    width_scale = TRAIN_WIDTH / IMG_WIDTH

    lines = list(train_lines)
    val_lines = list(val_lines) if val_lines is not None else []
    print(f"[rowcls] {len(lines)} train / {len(val_lines)} val samples. "
          f"griding={griding}, {TRAIN_WIDTH}x{TRAIN_HEIGHT}, augment={augment}, "
          f"geom_prob={geom_prob}, geom_strength={geom_strength}.", flush=True)

    best_val_ce = float("inf")  # for best-val checkpoint selection
    with open(f"{base_dir}/loss.txt", "w") as f:
        for epoch_num in range(epochs):
            epoch_start = time.time()
            print(f"[rowcls] Starting epoch {epoch_num+1}/{epochs}...", flush=True)
            random.shuffle(lines)
            epoch_loss = 0.0
            num_batches = 0
            max_grad_norm = 0.0
            # Image decode + augmentation is CPU-bound and far slower than the GPU
            # step, so batches are built ahead of time on a thread pool (OpenCV
            # releases the GIL) and consumed in order. Last partial batch dropped,
            # as before.
            parsed = [load_tusimple_line(jl, images_dir, width_scale=width_scale) for jl in lines]
            chunks = [parsed[i:i + batch_size]
                      for i in range(0, len(parsed) - batch_size + 1, batch_size)]

            def _make(chunk):
                return _build_batch_rowcls([c[0] for c in chunk], [c[1] for c in chunk],
                                           preprocess, "cpu", augment, model.num_rows,
                                           geom_prob=geom_prob, geom_strength=geom_strength)

            with ThreadPoolExecutor(max_workers=LOADER_THREADS) as pool:
                for imgs, lanes_norm, mask in pool.map(_make, chunks):
                    imgs = imgs.to(device, non_blocking=True)
                    lanes_norm = lanes_norm.to(device, non_blocking=True)
                    mask = mask.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(imgs)["row_logits"]                       # (B,lanes,rows,G+1)
                    targets = _rowcls_targets(lanes_norm, mask, griding)     # (B,lanes,rows)
                    ce = criterion(logits.reshape(-1, griding + 1), targets.reshape(-1))
                    # Sub-bin localization aux (present rows only).
                    x_norm, _ = model._soft_decode(logits)  # differentiable over all bins
                    denom = mask.sum().clamp(min=1)
                    aux = ((x_norm - lanes_norm).abs() * mask).sum() / denom
                    loss = ce + aux_weight * aux
                    loss.backward()
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0))
                    max_grad_norm = max(max_grad_norm, grad_norm)
                    optimizer.step()

                    num_batches += 1
                    ce_v = ce.item()
                    epoch_loss += ce_v
                    ts = time.strftime("%H:%M:%S")
                    print(f"[{ts}] Epoch [{epoch_num+1}/{epochs}], Batch {num_batches}, "
                          f"CE: {ce_v:.4f}, aux_px: {aux.item()*TRAIN_WIDTH:.2f}, grad_norm: {grad_norm:.2f}", flush=True)
                    if not math.isfinite(ce_v) or not math.isfinite(grad_norm):
                        print(f"[rowcls][ALERT] non-finite value (CE={ce_v}, grad_norm={grad_norm}) "
                              f"epoch {epoch_num+1} batch {num_batches}", flush=True)

            avg_ce = epoch_loss / max(num_batches, 1)
            if val_lines:
                val_ce, val_rms = _evaluate_rowcls(model, val_lines, preprocess, width_scale,
                                                   images_dir, batch_size, device, griding, criterion)
            else:
                val_ce, val_rms = None, None
            elapsed = time.time() - epoch_start
            val_str = (f", Val CE: {val_ce:.4f}, Val RMS: {val_rms:.1f}px"
                       if val_ce is not None else "")
            print(f"[rowcls] Epoch [{epoch_num+1}/{epochs}] complete in {elapsed:.1f}s. "
                  f"Train CE: {avg_ce:.4f}{val_str}, max grad_norm: {max_grad_norm:.2f}", flush=True)

            f.write(f"Epoch [{epoch_num+1}/{epochs}], Train CE: {avg_ce:.4f}{val_str}, "
                    f"Max Grad Norm: {max_grad_norm:.2f}\n")
            f.flush()

            # Always keep the most recent epoch; keep the best-val epoch as the
            # canonical weights.pth (what preview/backend consume) so an overfit
            # tail doesn't clobber the best checkpoint.
            ckpt = {'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch_num + 1, 'val_ce': val_ce}
            torch.save(ckpt, f"{base_dir}/weights_last.pth")
            if val_ce is None or val_ce < best_val_ce:
                best_val_ce = val_ce if val_ce is not None else best_val_ce
                torch.save(ckpt, f"{base_dir}/weights.pth")
                print(f"[rowcls] Saved checkpoint (best) to {base_dir}/weights.pth "
                      f"(val_ce={val_ce})", flush=True)
            else:
                print(f"[rowcls] epoch {epoch_num+1} val_ce={val_ce:.4f} "
                      f"(best={best_val_ce:.4f}); kept weights_last.pth only", flush=True)


# ---------------------------------------------------------------------------
# Phase B: cascaded Bezier head training (row CE + aux + Bezier loss)
# ---------------------------------------------------------------------------

def _row_y_norm(num_rows, device):
    """Fixed normalized row y-coordinates matching Lane_Visual's h_samples grid."""
    h = np.linspace(TRAIN_WIDTH * 240 / IMG_WIDTH, TRAIN_WIDTH * 710 / IMG_WIDTH, num_rows)
    return torch.tensor(h / TRAIN_HEIGHT, dtype=torch.float32, device=device)


def _evaluate_bezier(model, val_lines, preprocess, width_scale, images_dir,
                     batch_size, device, griding, ce_crit, y_norm):
    """Val row CE, decoded RMS-px (present rows), and Bezier curve L1."""
    model.eval()
    tot_ce = 0.0; nb = 0; sq = 0.0; npts = 0; tot_bz = 0.0; nbz = 0
    paths, labs = [], []
    with torch.no_grad():
        for jl in val_lines:
            p, ln = load_tusimple_line(jl, images_dir, width_scale=width_scale)
            paths.append(p); labs.append(ln)
            if len(paths) >= batch_size:
                imgs, lanes_norm, mask = _build_batch(paths, labs, preprocess, device)  # no aug on val
                out = model(imgs)
                logits, ctrl = out["row_logits"], out["bezier"]
                tot_ce += ce_crit(logits.reshape(-1, griding + 1),
                                  _rowcls_targets(lanes_norm, mask, griding).reshape(-1)).item()
                nb += 1
                x_norm, _ = model.decode(logits)
                err = (x_norm - lanes_norm) * mask * TRAIN_WIDTH
                sq += float((err ** 2).sum().item()); npts += int(mask.sum().item())
                bz, cnt = bezier_loss(ctrl, lanes_norm, mask, y_norm)
                if bz is not None:
                    tot_bz += bz.item() * cnt; nbz += cnt
                paths, labs = [], []
    model.train()
    return tot_ce / max(nb, 1), math.sqrt(sq / max(npts, 1)), tot_bz / max(nbz, 1)


def mbgd_bezier(model, train_lines, optimizer, epochs, images_dir, base_dir,
                batch_size=32, val_lines=None, griding=100, aux_weight=0.1,
                bezier_weight=1.0, augment=True, geom_prob=0.6, geom_strength=1.0):
    """Trains the cascaded Bezier head jointly with the row head.

    loss = CrossEntropy(row) + aux_weight * L1_row + bezier_weight * bezier_loss.
    Keeping the row CE in the objective anchors the row head so the cascade input
    stays meaningful. Best checkpoint is selected by val Bezier curve L1 (Phase-B
    objective) -> weights.pth; the rolling epoch goes to weights_last.pth.
    """
    print("[bezier] Loading model...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU", flush=True)
    model.to(device); model.train()
    assert model.bezier_mlp is not None, "model must be built with with_bezier=True"

    ce_crit = torch.nn.CrossEntropyLoss()
    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    width_scale = TRAIN_WIDTH / IMG_WIDTH
    y_norm = _row_y_norm(model.num_rows, device)

    lines = list(train_lines)
    val_lines = list(val_lines) if val_lines is not None else []
    print(f"[bezier] {len(lines)} train / {len(val_lines)} val. griding={griding}, "
          f"bezier_weight={bezier_weight}, augment={augment}.", flush=True)

    best_val_bz = float("inf")
    with open(f"{base_dir}/loss.txt", "w") as f:
        for epoch_num in range(epochs):
            epoch_start = time.time()
            print(f"[bezier] Starting epoch {epoch_num+1}/{epochs}...", flush=True)
            random.shuffle(lines)
            ep_ce = 0.0; ep_bz = 0.0; nb = 0; max_grad_norm = 0.0
            paths, labs = [], []

            for jl in lines:
                p, ln = load_tusimple_line(jl, images_dir, width_scale=width_scale)
                paths.append(p); labs.append(ln)
                if len(paths) >= batch_size:
                    imgs, lanes_norm, mask = _build_batch_rowcls(paths, labs, preprocess, device,
                                                                 augment, model.num_rows,
                                                                 geom_prob=geom_prob,
                                                                 geom_strength=geom_strength)
                    paths, labs = [], []

                    optimizer.zero_grad(set_to_none=True)
                    out = model(imgs)
                    logits, ctrl = out["row_logits"], out["bezier"]
                    ce = ce_crit(logits.reshape(-1, griding + 1),
                                 _rowcls_targets(lanes_norm, mask, griding).reshape(-1))
                    x_norm, _ = model._soft_decode(logits)  # differentiable over all bins
                    aux = ((x_norm - lanes_norm).abs() * mask).sum() / mask.sum().clamp(min=1)
                    bz, cnt = bezier_loss(ctrl, lanes_norm, mask, y_norm)
                    loss = ce + aux_weight * aux
                    if bz is not None:
                        loss = loss + bezier_weight * bz
                    loss.backward()
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0))
                    max_grad_norm = max(max_grad_norm, grad_norm)
                    optimizer.step()

                    nb += 1
                    ep_ce += ce.item()
                    bz_v = bz.item() if bz is not None else 0.0
                    ep_bz += bz_v
                    ts = time.strftime("%H:%M:%S")
                    print(f"[{ts}] Epoch [{epoch_num+1}/{epochs}], Batch {nb}, "
                          f"CE: {ce.item():.4f}, bezier: {bz_v:.4f}, grad_norm: {grad_norm:.2f}", flush=True)
                    if not math.isfinite(ce.item()) or not math.isfinite(grad_norm) or not math.isfinite(bz_v):
                        print(f"[bezier][ALERT] non-finite value epoch {epoch_num+1} batch {nb}", flush=True)

            avg_ce = ep_ce / max(nb, 1); avg_bz = ep_bz / max(nb, 1)
            if val_lines:
                val_ce, val_rms, val_bz = _evaluate_bezier(model, val_lines, preprocess, width_scale,
                                                           images_dir, batch_size, device, griding,
                                                           ce_crit, y_norm)
            else:
                val_ce = val_rms = val_bz = None
            elapsed = time.time() - epoch_start
            vstr = (f", Val CE: {val_ce:.4f}, Val RMS: {val_rms:.1f}px, Val bezier: {val_bz:.4f}"
                    if val_ce is not None else "")
            print(f"[bezier] Epoch [{epoch_num+1}/{epochs}] complete in {elapsed:.1f}s. "
                  f"Train CE: {avg_ce:.4f}, Train bezier: {avg_bz:.4f}{vstr}, "
                  f"max grad_norm: {max_grad_norm:.2f}", flush=True)
            f.write(f"Epoch [{epoch_num+1}/{epochs}], Train CE: {avg_ce:.4f}, "
                    f"Train bezier: {avg_bz:.4f}{vstr}\n")
            f.flush()

            ckpt = {'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch_num + 1, 'val_bezier': val_bz}
            torch.save(ckpt, f"{base_dir}/weights_last.pth")
            if val_bz is None or val_bz < best_val_bz:
                best_val_bz = val_bz if val_bz is not None else best_val_bz
                torch.save(ckpt, f"{base_dir}/weights.pth")
                print(f"[bezier] Saved checkpoint (best) to {base_dir}/weights.pth "
                      f"(val_bezier={val_bz})", flush=True)







