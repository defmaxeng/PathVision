# Ground Truth Package

This package provides functionality for extracting ground truth camera pose data from video files using the VGGT model.

## Overview

The ground truth package processes video files to extract camera head predictions, including position coordinates, rotation, and camera parameters (extrinsics and intrinsics).

## Main Function

### `get_ground_truth()`

Located in `ground_truth.py`, this is the primary interface for the package.

**Import:**

```python
from app.ground_truth.ground_truth import get_ground_truth
```

**Parameters:**

- `video_filepaths` (list): List of paths to video files to process
- `seconds_per_video` (float): Duration in seconds from which to extract frames for VGGT processing
- `start_timestep` (float): Starting timestamp (in seconds) for frame extraction
- `time_between_photos` (float): Time interval (in seconds) between consecutive extracted frames

**Returns:**

- Camera head point coordinates
- Rotation data
- Extrinsics (camera external parameters)
- Intrinsics (camera internal parameters)

**Example Usage:**

```python
from app.ground_truth.ground_truth import get_ground_truth

video_paths = [
    '/path/to/video1.mp4',
    '/path/to/video2.mp4'
]

results = get_ground_truth(
    video_filepaths=video_paths,
    seconds_per_video=10.0,
    start_timestep=5.0,
    time_between_photos=0.5
)

coordinates, rotation, extrinsics, intrinsics = results
```

## Workflow

1. **Model Loading**: VGGT model is loaded once at the start
2. **Video Processing**: Each video in the list is processed sequentially
3. **Frame Extraction**: Uses video utilities from `app/utils/` to extract frames based on the timing parameters
4. **Batch Inference**: Extracted frames are batched and fed to VGGT
5. **Prediction Extraction**: Camera head predictions, rotation, extrinsics, and intrinsics are extracted and returned

## Files

### `ground_truth.py`

Main entry point containing the `get_ground_truth()` function. Handles model loading, orchestrates the processing pipeline, and returns camera pose predictions.

## Dependencies

This package relies on:

- `app.utils.get_images_from_video` (or `app.utils.video_utils`) for video frame extraction
- `app.model.vggt` for camera pose predictions

## Notes

- The VGGT model is loaded once and reused for all video processing to improve efficiency
- Frame extraction timing is controlled by `start_timestep`, `seconds_per_video`, and `time_between_photos`
- All videos are processed in the order provided in the `video_filepaths` list
