from typing import Any, List, Sequence, Tuple
from app.utils.get_images_from_video import get_images_from_video
from app.utils.load_fn import load_and_preprocess_images_from_video
from app.models.vggt.vggt.models.vggt import VGGT
from app.models.vggt.vggt.utils.pose_enc import pose_encoding_to_extri_intri
import torch

def get_ground_truth(
	video_filepaths: Sequence[str],
	seconds_per_video: float,
	start_timestep: float,
	time_between_photos: float,
) -> Tuple[List[Any], List[Any], List[Any], List[Any]]:
	if time_between_photos <= 0:
		raise ValueError("time_between_photos must be > 0")

	coordinates: List[Any] = []
	rotation: List[Any] = []
	extrinsics: List[Any] = []
	intrinsics: List[Any] = []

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
		
		# Extract rotation matrices and translation vectors
		# R shape: [S, 3, 3], t shape: [S, 3]
		R = extri[:, :3, :3]
		t = extri[:, :3, 3]
		
		coordinates.append(t)
		rotation.append(R)
		extrinsics.append(extri)
		intrinsics.append(intri)

	return coordinates, rotation, extrinsics, intrinsics
