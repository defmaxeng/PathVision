import os
import cv2
from typing import Optional
from app.utils.get_images_from_video import get_images_from_video


def save_video_frames_to_folder(
    video_filepath: str,
    output_folder: str,
    seconds_per_video: float = 39.0,
    start_timestep: float = 0.0,
    time_between_photos: float = 1.0,
    frame_format: str = "png"
) -> int:
    """
    Extract frames from video and save them to a folder.
    
    Args:
        video_filepath: Path to the video file
        output_folder: Path to folder where frames will be saved
        seconds_per_video: Duration in seconds to extract
        start_timestep: Starting timestamp in seconds
        time_between_photos: Time interval between frames in seconds
        frame_format: Image format (png, jpg, etc.)
    
    Returns:
        Number of frames saved
    """
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Extract frames from video
    print(f"Extracting frames from {video_filepath}...")
    frames = get_images_from_video(
        video_filepath=video_filepath,
        seconds_per_video=seconds_per_video,
        start_timestep=start_timestep,
        time_between_photos=time_between_photos
    )
    
    print(f"Extracted {len(frames)} frames")
    
    # Save each frame
    for idx, frame in enumerate(frames):
        filename = f"frame_{idx:04d}.{frame_format}"
        filepath = os.path.join(output_folder, filename)
        
        success = cv2.imwrite(filepath, frame)
        if success:
            print(f"  ✓ Saved {filename}")
        else:
            print(f"  ✗ Failed to save {filename}")
    
    print(f"\nAll {len(frames)} frames saved to {output_folder}")
    return len(frames)


if __name__ == "__main__":
    video_path = "/home/chocolatechip/path_vision/datasets/bdd100k/videos/extracted/bdd100k/videos/test/cabc30fc-e7726578.mov"
    output_folder = "/home/chocolatechip/path_vision/datasets/testfolder"
    
    save_video_frames_to_folder(
        video_filepath=video_path,
        output_folder=output_folder,
        seconds_per_video=39.0,
        start_timestep=0.0,
        time_between_photos=1.0,
        frame_format="png"
    )
