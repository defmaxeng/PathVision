from app.utils.save_video_frames import save_video_frames_to_folder

if __name__ == "__main__":
    video_path = "/home/chocolatechip/path_vision/datasets/bdd100k/videos/extracted/bdd100k/videos/test/cabc30fc-e7726578.mov"
    output_folder = "/home/chocolatechip/path_vision/datasets/testfolder"
    
    print("Extracting frames from video...")
    num_frames = save_video_frames_to_folder(
        video_filepath=video_path,
        output_folder=output_folder,
        seconds_per_video=39.0,
        start_timestep=0.0,
        time_between_photos=1.0,
        frame_format="png"
    )
    
    print(f"\n✓ Successfully saved {num_frames} frames to {output_folder}")
