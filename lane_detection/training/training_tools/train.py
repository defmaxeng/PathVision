import os
import json
import cv2
import torch
from torchvision import transforms
import random
import numpy as np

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

# Mini_Batch Gradient Descent
def mbgd(model, json_file_path, criterion, optimizer, epochs, images_dir, base_dir, batch_size=16):
    print("[train] Loading model...")
    print("CUDA available:", torch.cuda.is_available())
    print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU detected")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device) # put the model in the gpu
    # Put the model in training mode
    model.train()
    print("[train] Model loaded and in training mode.")

    # Define preprocessing to turn image into the tensor
    preprocess = transforms.Compose([
            transforms.ToPILImage(), # (H, W, RGB)
            transforms.ToTensor(), # RGB, H, W, pixel values normalized [0, 1]
    ])

    # Lane label x-coordinates are in the raw 1280-wide TuSimple pixel space;
    # rescale them to match the resized training image (see TRAIN_WIDTH/HEIGHT).
    width_scale = TRAIN_WIDTH / IMG_WIDTH

    # Read the lines of the json file
    print(f"[train] Loading labels from {json_file_path}...")
    with open(json_file_path, 'r') as f:
        lines = f.readlines()
    print(f"[train] Loaded {len(lines)} training samples. Training at {TRAIN_WIDTH}x{TRAIN_HEIGHT}.")

    # Start Writing
    with open(f"{base_dir}/loss.txt", "w") as f:
        for epoch_num in range(epochs):
            print(f"[train] Starting epoch {epoch_num+1}/{epochs}...")
            random.shuffle(lines)
            epoch_loss = 0.0  # keep track of epoch_loss
            num_batches = 0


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

                    # a. Create lists of tensors for (image, label, and mask) -> will later be stacked into a batch to send to the netowrk
                    # Assemble input image batch with shape (B, RGB, H, W), resized to match inference resolution
                    input_batch_imgs = [
                        preprocess(cv2.resize(cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB), (TRAIN_WIDTH, TRAIN_HEIGHT)))
                        for image_path in raw_image_path_list
                    ]

                    # Assemble correct lane label batch with shape (B, 4, 48)
                    lanes_label_tensor_list = []
                    mask_tensor_list = []

                    for lanes in lanes_label_list:
                        lanes_tensor = torch.tensor(lanes, dtype=torch.float32)
                        mask_tensor = (lanes_tensor != -2).float()
                        lanes_tensor[lanes_tensor == -2] = 0.0


                        lanes_label_tensor_list.append(lanes_tensor)
                        mask_tensor_list.append(mask_tensor)

                    # b. Stack the tensors and move them to the gpu
                    input_batch_tensor = torch.stack(input_batch_imgs, dim=0).to(device)
                    lanes_label_batch_tensor = torch.stack(lanes_label_tensor_list, dim=0).to(device)
                    mask_batch_tensor = torch.stack(mask_tensor_list, dim=0).to(device)

                    lanes_label_list = []
                    raw_image_path_list = []

                    # c. Run the network
                    optimizer.zero_grad(set_to_none=True)                                           # 1. Clear the Gradient
                    outputs = model(input_batch_tensor) # (b, out_rows, out_cols)                                            # 2. For-Prop




                    loss = criterion(outputs, lanes_label_batch_tensor, mask_batch_tensor)          # 3. Calculate Loss
                    loss.backward()                                                                 # 4. Back-Prop
                    optimizer.step()                                                                # 5. Gradient Descent

                    # d. Print average loss per image in the batch (not criterion's
                    # per-valid-point average, and not accumulated across batches)
                    with torch.no_grad():
                        avg_loss_per_image = (((outputs - lanes_label_batch_tensor) ** 2 * mask_batch_tensor).sum() / input_batch_tensor.size(0)).item()

                    num_batches += 1
                    print(f"Epoch [{epoch_num+1}/{epochs}], Batch {num_batches}, Avg loss/image: {avg_loss_per_image:.4f}")
                    epoch_loss += avg_loss_per_image




            avg_loss = epoch_loss / max(num_batches, 1)
            print(f"[train] Epoch [{epoch_num+1}/{epochs}] complete. Avg loss/image: {avg_loss:.4f}")

            # Save output
            f.write(f"Epoch [{epoch_num+1}/{epochs}], Avg Loss: {avg_loss:.4f}\n")

            # Save Network, will keep overwriting till the end
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),

            }, f"{base_dir}/weights.pth")
            print(f"[train] Saved checkpoint to {base_dir}/weights.pth")







