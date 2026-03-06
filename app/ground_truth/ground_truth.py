from typing import Any, List, Sequence, Tuple, Optional
from app.utils.get_images_from_video import get_images_from_video
from app.utils.load_fn import load_and_preprocess_images_from_video
from app.models.vggt.vggt.models.vggt import VGGT
from app.models.vggt.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from app.ground_truth.align_trajectory_umeyama import (
	umeyama_alignment,
	camera_centers_from_extrinsics_w2c,
	align_extrinsics_w2c,
)
import torch
import numpy as np

def get_ground_truth(
	video_filepaths: Sequence[str],
	seconds_per_video: float,
	start_timestep: float,
	time_between_photos: float,
	reference_trajectories: Optional[List[np.ndarray]] = None,
) -> Tuple[List[Any], List[Any], List[Any], List[Any], Optional[List[np.ndarray]]]:
	if time_between_photos <= 0:
		raise ValueError("time_between_photos must be > 0")

	if reference_trajectories is not None and len(reference_trajectories) != len(video_filepaths):
		raise ValueError("reference_trajectories length must match video_filepaths length")

	coordinates: List[Any] = []
	rotation: List[Any] = []
	extrinsics: List[Any] = []
	intrinsics: List[Any] = []
	alignment_params: List[Tuple[float, np.ndarray, np.ndarray]] = []  # (s, R, t) per video

	device = "cuda" if torch.cuda.is_available() else "cpu"
	print(f"Using device: {device}")
	print("Initializing and loading VGGT model...")
	
	model = VGGT()
	_URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
	model.load_state_dict(torch.hub.load_state_dict_from_url(_URL))

	model.eval()
	model = model.to(device)
	dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

	
	for i in range(len(video_filepaths)):
		video_filepath = video_filepaths[i]
		images = load_and_preprocess_images_from_video(
			video_filepath=video_filepath,
			seconds_per_video=seconds_per_video,
			start_timestep=start_timestep,
			time_between_photos=time_between_photos,
		).to(device)

		with torch.no_grad():
			with torch.cuda.amp.autocast(dtype=dtype):
				predictions = model(images)

		# Get pose encoding (last iteration) - Shape: [1, S, 9] where S is number of frames
		pose_enc = predictions["pose_enc"]
		
		# Convert to extrinsics and intrinsics
		image_size_hw = images.shape[-2:]  # (height, width)
		extri, intri = pose_encoding_to_extri_intri(pose_enc, image_size_hw)
		
		# Remove batch dimension and move to CPU
		# extri shape: [1, S, 3, 4] -> [S, 3, 4]
		# intri shape: [1, S, 3, 3] -> [S, 3, 3]
		extri = extri.squeeze(0).cpu()
		intri = intri.squeeze(0).cpu()
		
		# Apply Umeyama alignment if reference trajectory provided
		if reference_trajectories is not None:
			ref_traj = reference_trajectories[i]
			
			if ref_traj.shape[0] != extri.shape[0]:
				raise ValueError(
					f"Video {i}: reference trajectory has {ref_traj.shape[0]} frames "
					f"but VGGT extracted {extri.shape[0]} frames. "
					f"Check timestamps/sampling."
				)
			
			# Get camera centers from extrinsics
			cam_centers_vis = camera_centers_from_extrinsics_w2c(extri.numpy())
			
			# Compute Umeyama alignment
			print(f"Computing Umeyama alignment for video {i}...")
			s, R_align, t_align = umeyama_alignment(cam_centers_vis, ref_traj, with_scale=True)
			print(f"  Scale: {s:.6f}, Rotation norm: {np.linalg.norm(R_align):.4f}")
			alignment_params.append((s, R_align, t_align))
			
			# Apply alignment to extrinsics
			extri = align_extrinsics_w2c(extri.numpy(), s, R_align, t_align)
			extri = torch.from_numpy(extri).float()
		else:
			alignment_params.append((1.0, np.eye(3), np.zeros(3)))
		
		# Extract rotation matrices and camera centers from aligned extrinsics
		# R shape: [S, 3, 3], camera_centers shape: [S, 3]
		R = extri[:, :3, :3]
		cam_centers = camera_centers_from_extrinsics_w2c(np.asarray(extri))
		
		coordinates.append(torch.from_numpy(cam_centers).float())
		rotation.append(R)
		extrinsics.append(extri)
		intrinsics.append(intri)

	return coordinates, rotation, extrinsics, intrinsics, alignment_params
