import numpy as np
import torch
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Union, Tuple
from einops import rearrange
from decord import VideoReader


def get_frame_indices(num_frames: int, total_frames: int, frame_stride: int = 1, augment: bool = False) -> List[int]:
    """Get frame indices to sample from video.
    
    Args:
        num_frames: Number of frames to sample
        total_frames: Total number of frames in video
        frame_stride: Stride for sampling frames
        augment: Whether to augment the video by randomly sampling a contiguous segment. If False, will sample from the center (or the beginning if video is shorter than required).
    
    Returns:
        List of frame indices
    """
    # Calculate required frames with stride
    required_frames = num_frames * frame_stride
    
    if required_frames > total_frames:
        # If video is shorter than required, sample with repetition
        # Sample evenly spaced frames
        indices = np.linspace(0, total_frames - 1, num_frames).astype(int)
    else:
        # Random start position for temporal augmentation
        if augment:
            max_start = total_frames - required_frames
            start_idx = np.random.randint(0, max_start + 1)
        else:
            # Center crop
            # start_idx = (total_frames - required_frames) // 2
            # Crop from the beginning
            start_idx = 0
        
        # Sample frames with stride
        indices = list(range(start_idx, start_idx + required_frames, frame_stride))
    
    return indices


def load_video(video_path: str, num_frames: Optional[int] = None, frame_stride: int = 1, augment: bool = False, output_type: str = "torch") -> torch.Tensor:
    vr = VideoReader(video_path)
    print('Total frames:', len(vr))
    if num_frames is not None:
        frame_idx = get_frame_indices(num_frames=num_frames, total_frames=len(vr), frame_stride=frame_stride, augment=augment)
    else:
        frame_idx = list(range(len(vr)))
    video = vr.get_batch(frame_idx).asnumpy()  # (F, H, W, 3)
    if output_type == "torch":
        video = torch.from_numpy(video)
        video = rearrange(video, "f h w c -> f c h w")  # (F, 3, H, W)
    else:
        assert output_type == "numpy", f"Unsupported output type: {output_type}"
    return video
