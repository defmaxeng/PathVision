"""
Test script for get_images_from_video function
"""
import sys
from app.utils.get_images_from_video import get_images_from_video
import cv2

def test_get_images_from_video():
    video_path = "/home/chocolatechip/path_vision/datasets/bdd100k/videos/extracted/bdd100k/videos/test/cabc30fc-e7726578.mov"
    
    print("Testing get_images_from_video...")
    print(f"Video path: {video_path}")
    print(f"seconds_per_video: 3.0")
    print(f"start_timestep: 5.0")
    print(f"time_between_photos: 0.5")
    print()
    
    try:
        frames = get_images_from_video(
            video_filepath=video_path,
            seconds_per_video=3.0,
            start_timestep=5.0,
            time_between_photos=0.5
        )
        
        print(f"✓ Successfully extracted frames!")
        print(f"Number of frames extracted: {len(frames)}")
        
        if len(frames) > 0:
            print(f"Frame shape: {frames[0].shape}")
            print(f"Frame dtype: {frames[0].dtype}")
            print(f"\nFirst frame info:")
            print(f"  - Height: {frames[0].shape[0]}")
            print(f"  - Width: {frames[0].shape[1]}")
            print(f"  - Channels: {frames[0].shape[2]}")
            print("Size of first extracted frame: ", frames[0].shape)
            cv2.imshow("First extracted frame", frames[0])
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            print("⚠ No frames were extracted")
            return False
        
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_get_images_from_video()
    sys.exit(0 if success else 1)
