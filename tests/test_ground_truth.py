"""
Test script for get_ground_truth function
"""
import sys
import json
import numpy as np
import torch
from app.ground_truth.ground_truth import get_ground_truth
from app.sensor_processing.gps_to_enu import gps_to_enu


def test_get_ground_truth():
    video_path = "/home/chocolatechip/path_vision/datasets/bdd100k/videos/extracted/bdd100k/videos/test/cabc30fc-e7726578.mov"
    json_path = "/home/chocolatechip/path_vision/datasets/bdd100k/100k/test/cabc30fc-e7726578.json"
    
    print("Testing get_ground_truth with GPS reference trajectory...")
    print(f"Video path: {video_path}")
    print(f"JSON path: {json_path}")
    print(f"seconds_per_video: 39.0")
    print(f"start_timestep: 0")
    print(f"time_between_photos: 1")
    print()
    
    try:
        # Load GPS data from JSON
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        print(f"✓ Loaded JSON data")
        
        # Extract GPS coordinates
        if 'gps' not in data:
            print("⚠ No 'gps' field in JSON, proceeding without reference trajectory")
            gps_data = None
        else:
            gps_data = data['gps']
            print(f"  - Found {len(gps_data)} GPS points")
        
        # Convert GPS to ENU if available
        reference_trajectory = None
        if gps_data and len(gps_data) > 0:
            print(f"  - Converting GPS to ENU coordinates...")
            
            # gps_to_enu takes a list of dicts with timestamp, longitude, latitude
            enu_results = gps_to_enu(gps_data)
            
            if enu_results and len(enu_results) > 0:
                # Extract ENU coordinates from results
                enu_points = np.array([[point['x'], point['y'], point['z']] for point in enu_results])
                reference_trajectory = [enu_points]
                
                print(f"  - Converted to ENU coordinates")
                print(f"  - ENU trajectory shape: {enu_points.shape}")
                num_enu = min(40, enu_points.shape[0])
                print(f"\nFirst {num_enu} ENU GPS coordinates:")
                for idx in range(num_enu):
                    print(f"  [ENU {idx}] {enu_points[idx]}")
            else:
                print("⚠ Failed to convert GPS to ENU")
                reference_trajectory = None
        
        # Call get_ground_truth with reference trajectory
        coordinates, rotation, extrinsics, intrinsics, alignment_params = get_ground_truth(
            video_filepaths=[video_path],
            seconds_per_video=38,
            start_timestep=0.6,
            time_between_photos=1,
            reference_trajectories=reference_trajectory
        )
        
        print(f"\n✓ Successfully processed video!")
        print(f"\nResults:")
        print(f"  - Coordinates: {type(coordinates)} with {len(coordinates)} items")
        print(f"  - Rotation: {type(rotation)} with {len(rotation)} items")
        print(f"  - Extrinsics: {type(extrinsics)} with {len(extrinsics)} items")
        print(f"  - Intrinsics: {type(intrinsics)} with {len(intrinsics)} items")
        print(f"  - Alignment params: {len(alignment_params)} (scale, R, t tuples)")
        
        if len(coordinates) > 0:
            print(f"\nFirst video results:")
            print(f"  - Coordinates shape: {coordinates[0].shape}")
            print(f"  - Rotation shape: {rotation[0].shape}")
            print(f"  - Extrinsics shape: {extrinsics[0].shape}")
            print(f"  - Intrinsics shape: {intrinsics[0].shape}")

            num_coords = min(40, coordinates[0].shape[0])
            print(f"\nFirst {num_coords} coordinates:")
            for idx in range(num_coords):
                print(f"  [{idx}] {coordinates[0][idx]}")
            
            s, R_align, t_align = alignment_params[0]
            print(f"\nAlignment params (video 0):")
            print(f"  - Scale: {s:.6f}")
            print(f"  - Rotation shape: {R_align.shape}")
            print(f"  - Translation shape: {t_align.shape}")
            print(f"  - Translation values: {t_align}")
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