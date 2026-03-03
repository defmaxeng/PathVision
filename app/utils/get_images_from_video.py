import cv2
import numpy as np
from typing import List


def get_images_from_video(
    video_filepath: str,
    seconds_per_video: float,
    start_timestep: float,
    time_between_photos: float
) -> List[np.ndarray]:
    """
    Extract frames from a video file at specified time intervals.
    
    Parameters:
        video_filepath (str): Path to video file to process
        seconds_per_video (float): Duration in seconds from which to extract frames
        start_timestep (float): Starting timestamp (in seconds) for frame extraction
        time_between_photos (float): Time interval (in seconds) between consecutive extracted frames
    
    Returns:
        List[np.ndarray]: List of extracted frames as numpy arrays
    """
    # Open the video file
    cap = cv2.VideoCapture(video_filepath)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_filepath}")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    if fps == 0:
        raise ValueError(f"Could not retrieve FPS from video: {video_filepath}")
    
    # Calculate frame numbers to extract
    start_frame = int(start_timestep * fps)
    end_frame = int((start_timestep + seconds_per_video) * fps)
    frame_interval = int(time_between_photos * fps)
    
    frames = []
    
    # Extract frames at the specified intervals
    for frame_num in range(start_frame, end_frame, frame_interval):
        # Set the position to the desired frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        
        ret, frame = cap.read()
        
        if not ret:
            break
        
        frames.append(frame)
    
    cap.release()
    
    return frames
