"""
Test script for get_ground_truth function
"""
import sys
import torch
from app.ground_truth.ground_truth import get_ground_truth


def test_get_ground_truth():
    video_path = "/home/chocolatechip/path_vision/datasets/bdd100k/videos/extracted/bdd100k/videos/test/cabc30fc-e7726578.mov"
    
    print("Testing get_ground_truth...")
    print(f"Video path: {video_path}")
    print(f"seconds_per_video: 2.0")
    print(f"start_timestep: 5.0")
    print(f"time_between_photos: 0.5")
    print()
    
    try:
        coordinates, rotation, extrinsics, intrinsics = get_ground_truth(
            video_filepaths=[video_path],
            seconds_per_video=2.0,
            start_timestep=5.0,
            time_between_photos=0.5
        )
        
        print(f"✓ Successfully processed video!")
        print(f"\nResults:")
        print(f"  - Coordinates: {type(coordinates)} with {len(coordinates)} items")
        print(f"  - Rotation: {type(rotation)} with {len(rotation)} items")
        print(f"  - Extrinsics: {type(extrinsics)} with {len(extrinsics)} items")
        print(f"  - Intrinsics: {type(intrinsics)} with {len(intrinsics)} items")
        
        if len(coordinates) > 0:
            print(f"\nFirst video results:")
            print(f"  - Coordinates[0]: {coordinates[0]}")
            print(f"  - Rotation[0]: {rotation[0]}")
            print(f"  - Extrinsics[0]: {extrinsics[0]}")
            print(f"  - Intrinsics[0]: {intrinsics[0]}")
            
            # If the results are tensors, print their shapes
            if coordinates[0] is not None and isinstance(coordinates[0], torch.Tensor):
                print(f"\nTensor shapes:")
                print(f"  - Coordinates shape: {coordinates[0].shape}")
            if rotation[0] is not None and isinstance(rotation[0], torch.Tensor):
                print(f"  - Rotation shape: {rotation[0].shape}")
            if extrinsics[0] is not None and isinstance(extrinsics[0], torch.Tensor):
                print(f"  - Extrinsics shape: {extrinsics[0].shape}")
            if intrinsics[0] is not None and isinstance(intrinsics[0], torch.Tensor):
                print(f"  - Intrinsics shape: {intrinsics[0].shape}")
        else:
            print("⚠ No results were returned")
            return False
        
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_get_ground_truth()
    sys.exit(0 if success else 1)
