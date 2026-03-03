# app.utils

## `get_images_from_video.py`

### Purpose

`get_images_from_video` extracts a sequence of frames from a video using OpenCV, sampled at fixed time intervals from a specified start time.

### Function

```python
def get_images_from_video(
    video_filepath: str,
    seconds_per_video: float,
    start_timestep: float,
    time_between_photos: float
) -> List[np.ndarray]
```

### Parameters

- `video_filepath`: Absolute or relative path to the video file.
- `seconds_per_video`: Duration (in seconds) of video content to sample.
- `start_timestep`: Start time (in seconds) in the video where sampling begins.
- `time_between_photos`: Time gap (in seconds) between sampled frames.

### What it does

1. Opens the video with `cv2.VideoCapture`.
2. Validates that the video can be opened.
3. Reads FPS (`cv2.CAP_PROP_FPS`) and validates it is non-zero.
4. Converts time-based parameters into frame indices:
   - `start_frame = int(start_timestep * fps)`
   - `end_frame = int((start_timestep + seconds_per_video) * fps)`
   - `frame_interval = int(time_between_photos * fps)`
5. Iterates from `start_frame` to `end_frame` in steps of `frame_interval`.
6. Seeks to each target frame using `cv2.CAP_PROP_POS_FRAMES`, reads it, and appends successful reads.
7. Stops early if a frame cannot be read.
8. Releases the capture and returns the collected frames.

### Return value

- A `List[np.ndarray]` where each array is one extracted video frame (OpenCV image format).

### Errors raised

- Raises `ValueError` if the video cannot be opened.
- Raises `ValueError` if FPS cannot be retrieved (equals `0`).

### Notes

- Frames are returned in OpenCV BGR channel order.
- Frame selection uses integer frame indices derived from timestamps.
