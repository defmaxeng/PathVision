# Camera Predictions from VGGT Model

## Overview

The VGGT model's camera head produces pose encodings that can be converted to standard camera extrinsics and intrinsics.

## `pred_pose_enc_list` Structure

### Shape

`pred_pose_enc_list` is a **list** containing pose predictions from iterative refinement:

- **Type:** `List[torch.Tensor]`
- **Length:** `num_iterations` (default: 4)
- **Each element shape:** `[B, S, 9]`
  - `B` = Batch size
  - `S` = Sequence length (number of video frames/images)
  - `9` = Pose encoding dimensions

### Pose Encoding Format (9 dimensions)

The 9-dimensional encoding for each camera pose contains:

```python
pose_encoding[..., 0:3]   # Translation T (3D absolute translation vector)
pose_encoding[..., 3:7]   # Quaternion quat (4D rotation as quaternion, normalized)
pose_encoding[..., 7:8]   # Field of View height (fov_h in radians)
pose_encoding[..., 8:9]   # Field of View width (fov_w in radians)
```

## Usage Example

### 1. Get Predictions from Model

```python
from app.models.vggt.vggt.models.vggt import VGGT
import torch

# Load model
model = VGGT()
model.load_state_dict(torch.hub.load_state_dict_from_url(_URL))
model.eval()
model = model.to(device)

# Run inference
with torch.no_grad():
    with torch.cuda.amp.autocast(dtype=dtype):
        predictions = model(images)  # images shape: [B, S, 3, H, W]

# Access pose encoding (uses last iteration by default)
pose_enc = predictions["pose_enc"]  # Shape: [B, S, 9]

# Or access all iterations
pose_enc_list = predictions["pose_enc_list"]  # List of 4 tensors, each [B, S, 9]
```

### 2. Convert to Extrinsics and Intrinsics

```python
from app.models.vggt.vggt.utils.pose_enc import pose_encoding_to_extri_intri

# Get image dimensions (height, width)
image_size_hw = images.shape[-2:]  # e.g., (518, 518)

# Convert pose encoding to camera parameters
extrinsics, intrinsics = pose_encoding_to_extri_intri(
    pose_encoding=predictions["pose_enc"],
    image_size_hw=image_size_hw,
    pose_encoding_type="absT_quaR_FoV",  # default
    build_intrinsics=True  # set False to skip intrinsics
)
```

### 3. Output Shapes

**Extrinsics** (`extrinsics`):

- **Shape:** `[B, S, 3, 4]`
- **Format:** `[R | t]` where:
  - `R` = 3×3 rotation matrix (first 3 columns)
  - `t` = 3×1 translation vector (last column)
- **Coordinate system:** OpenCV (x-right, y-down, z-forward)
- **Transformation:** Camera-from-world (world to camera)

**Intrinsics** (`intrinsics`):

- **Shape:** `[B, S, 3, 3]`
- **Format:** Standard camera matrix in pixels:
  ```
  [[fx,  0, cx],
   [ 0, fy, cy],
   [ 0,  0,  1]]
  ```

  - `fx`, `fy` = focal lengths (computed from field of view)
  - `cx`, `cy` = principal point (set to W/2, H/2)

### 4. Extract Per-Frame Data

```python
# For a specific video (batch index 0) and frame (sequence index 5)
batch_idx = 0
frame_idx = 5

# Get single frame pose
frame_pose = pose_enc[batch_idx, frame_idx, :]  # Shape: [9]

# Get single frame extrinsics and intrinsics
frame_extrinsics = extrinsics[batch_idx, frame_idx, :, :]  # Shape: [3, 4]
frame_intrinsics = intrinsics[batch_idx, frame_idx, :, :]  # Shape: [3, 3]

# Extract rotation and translation
R = frame_extrinsics[:3, :3]  # 3×3 rotation matrix
t = frame_extrinsics[:3, 3]   # 3×1 translation vector
```

### 5. Complete Example in get_ground_truth

```python
def get_ground_truth(
    video_filepaths: Sequence[str],
    seconds_per_video: float,
    start_timestep: float,
    time_between_photos: float,
) -> Tuple[List[Any], List[Any], List[Any], List[Any]]:

    coordinates: List[Any] = []
    rotation: List[Any] = []
    extrinsics_list: List[Any] = []
    intrinsics_list: List[Any] = []

    # Load model once
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VGGT()
    _URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
    model.load_state_dict(torch.hub.load_state_dict_from_url(_URL))
    model.eval()
    model = model.to(device)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    for i in range(len(video_filepaths)):
        video_filepath = video_filepaths[i]

        # Load and preprocess frames
        images = load_and_preprocess_images_from_video(
            video_filepath=video_filepath,
            seconds_per_video=seconds_per_video,
            start_timestep=start_timestep,
            time_between_photos=time_between_photos,
        ).to(device)

        # Run model
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=dtype):
                predictions = model(images)

        # Get pose encoding (last iteration)
        pose_enc = predictions["pose_enc"]  # Shape: [1, S, 9] (batch size 1)

        # Convert to extrinsics and intrinsics
        image_size_hw = images.shape[-2:]
        extrinsics, intrinsics = pose_encoding_to_extri_intri(
            pose_enc,
            image_size_hw
        )

        # Store results (removing batch dimension)
        extrinsics_list.append(extrinsics.squeeze(0).cpu())  # Shape: [S, 3, 4]
        intrinsics_list.append(intrinsics.squeeze(0).cpu())  # Shape: [S, 3, 3]

        # Extract rotation and translation
        R = extrinsics[0, :, :3, :3]  # Shape: [S, 3, 3]
        t = extrinsics[0, :, :3, 3]   # Shape: [S, 3]

        rotation.append(R.cpu())
        coordinates.append(t.cpu())

    return coordinates, rotation, extrinsics_list, intrinsics_list
```

## Field of View Details

The field of view values are in **radians** and represent:

- `fov_h`: Vertical field of view (height direction)
- `fov_w`: Horizontal field of view (width direction)

**Conversion to focal lengths:**

```python
fy = (H / 2.0) / torch.tan(fov_h / 2.0)
fx = (W / 2.0) / torch.tan(fov_w / 2.0)
```

## Coordinate Systems

- **OpenCV convention:** x-right, y-down, z-forward
- **Extrinsics:** Transform points from world coordinates to camera coordinates
- **Translation:** Camera center in world coordinates (after inverting the transformation)

## Notes

- The model performs **iterative refinement** (default 4 iterations)
- Each iteration improves the pose estimate
- Use the **last iteration** (`pose_enc_list[-1]` or `predictions["pose_enc"]`) for final results
- All predictions are in the same coordinate frame across the sequence
- Batch dimension is typically 1 for video processing
