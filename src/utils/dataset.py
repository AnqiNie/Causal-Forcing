import os
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Any, Dict, List, Optional, Union, Tuple, Iterable
import lmdb
import json
from pathlib import Path
from PIL import Image
import glob

try:
    import decord
    from decord import VideoReader, cpu, gpu
    DECORD_AVAILABLE = True
except ImportError:
    DECORD_AVAILABLE = False

try:
    from transformers import AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

from .lmdb import get_array_shape_from_lmdb, retrieve_row_from_lmdb, open_lmdb


def sample_sub_sequence(sequence: Iterable, num_samples: int, mode: str = "uniform") -> List:
    if mode == "uniform":
        indices = np.linspace(0, len(sequence) - 1, num_samples, dtype=int)
    elif mode == 'random':
        indices = np.random.choice(len(sequence), num_samples, replace=False)
        indices.sort()
    elif mode == 'first':
        indices = np.arange(num_samples)
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    return [sequence[i] for i in indices]


class TextDataset(Dataset):
    def __init__(self, prompt_path, extended_prompt_path=None, max_samples=-1):
        with open(prompt_path, encoding="utf-8") as f:
            self.prompt_list = [line.rstrip() for line in f]

        if extended_prompt_path is not None:
            with open(extended_prompt_path, encoding="utf-8") as f:
                self.extended_prompt_list = [line.rstrip() for line in f]
            assert len(self.extended_prompt_list) == len(self.prompt_list)
        else:
            self.extended_prompt_list = None

        if max_samples > 0:
            self.prompt_list = sample_sub_sequence(self.prompt_list, max_samples)
            if self.extended_prompt_list is not None:
                self.extended_prompt_list = sample_sub_sequence(self.extended_prompt_list, max_samples)

    def __len__(self):
        return len(self.prompt_list)

    def __getitem__(self, idx):
        batch = {
            "prompts": self.prompt_list[idx],
            "idx": idx,
        }
        if self.extended_prompt_list is not None:
            batch["extended_prompts"] = self.extended_prompt_list[idx]
        return batch


class ODERegressionLMDBDataset(Dataset):
    def __init__(self, data_path: str, max_pair: int = int(1e8)):
        self.env = lmdb.open(data_path, readonly=True,
                             lock=False, readahead=False, meminit=False)

        self.latents_shape = get_array_shape_from_lmdb(self.env, 'latents')
        self.max_pair = max_pair

    def __len__(self):
        return min(self.latents_shape[0], self.max_pair)

    def __getitem__(self, idx):
        """
        Outputs:
            - prompts: List of Strings
            - latents: Tensor of shape (num_denoising_steps, num_frames, num_channels, height, width). It is ordered from pure noise to clean image.
        """
        latents = retrieve_row_from_lmdb(
            self.env,
            "latents", np.float16, idx, shape=self.latents_shape[1:]
        )

        if len(latents.shape) == 4:
            latents = latents[None, ...]

        prompts = retrieve_row_from_lmdb(
            self.env,
            "prompts", str, idx
        )
        return {
            "prompts": prompts,
            "ode_latent": torch.tensor(latents, dtype=torch.float32)
        }


class LatentLMDBDataset(Dataset):
    def __init__(self, data_path: str, max_pair: int = int(1e8)):
        self.env = open_lmdb(data_path, readonly=True, lock=False, readahead=False, meminit=False)
        self.latents_shape = get_array_shape_from_lmdb(self.env, 'latents')
        self.max_pair = max_pair

    def __len__(self):
        return min(self.latents_shape[0], self.max_pair)

    def __getitem__(self, idx):
        """
        Outputs:
            - prompts: List of Strings
            - latents: Tensor of shape (num_denoising_steps, num_frames, num_channels, height, width). It is ordered from pure noise to clean image.
        """
        latents = retrieve_row_from_lmdb(
            self.env,
            "latents", np.float16, idx, shape=self.latents_shape[1:]
        )

        if len(latents.shape) == 4:
            latents = latents[None, ...]

        prompts = retrieve_row_from_lmdb(
            self.env,
            "prompts", str, idx
        )
        return {
            "prompts": prompts,
            "clean_latent": torch.tensor(latents, dtype=torch.float32)[-1]
        }


class ShardingLMDBDataset(Dataset):
    def __init__(self, data_path: Union[str, List[str]], max_pair: int = int(1e8)):
        self.envs = []
        self.index = []

        if isinstance(data_path, str):
            assert os.path.isdir(data_path), f"Expected data_path to be a directory, got {data_path}"
            if len(glob.glob(os.path.join(data_path, '*.mdb'))) > 0:
                data_path = [data_path]
            else:
                data_path = [os.path.join(data_path, fname) for fname in os.listdir(data_path)]

        for path in sorted(data_path):
            env = open_lmdb(path, readonly=True, lock=False, readahead=False, meminit=False)
            self.envs.append(env)

        self.latents_shape = [None] * len(self.envs)
        for shard_id, env in enumerate(self.envs):
            self.latents_shape[shard_id] = get_array_shape_from_lmdb(env, 'latents')
            for local_i in range(self.latents_shape[shard_id][0]):
                self.index.append((shard_id, local_i))

        if len(self.index) > max_pair:
            # Uniformly sample max_pair indices from the full index list
            self.index = sample_sub_sequence(self.index, max_pair)

        self.max_pair = max_pair

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        """
            Outputs:
                - prompts: List of Strings
                - latents: Tensor of shape (num_denoising_steps, num_frames, num_channels, height, width). It is ordered from pure noise to clean image.
        """
        shard_id, local_idx = self.index[idx]

        latents = retrieve_row_from_lmdb(
            self.envs[shard_id],
            array_name="latents",
            dtype=np.float16,
            row_index=local_idx,
            shape=self.latents_shape[shard_id][1:]
        )

        if len(latents.shape) == 4:
            latents = latents[None, ...]

        prompts = retrieve_row_from_lmdb(
            self.envs[shard_id],
            array_name="prompts",
            dtype=str,
            row_index=local_idx
        )
        
        return {
            "prompts": prompts,
            "clean_latent": torch.tensor(latents, dtype=torch.float32)[-1]
            # "ode_latent": torch.tensor(latents, dtype=torch.float32)
        }


class TextImagePairDataset(Dataset):
    def __init__(
        self,
        data_dir,
        transform=None,
        eval_first_n=-1,
        pad_to_multiple_of=None,
    ):
        """
        Args:
            data_dir (str): Path to the directory containing:
                - target_crop_info_*.json (metadata file)
                - */ (subdirectory containing images with matching aspect ratio)
            transform (callable, optional): Optional transform to be applied on the image
        """
        self.transform = transform
        data_dir = Path(data_dir)

        # Find the metadata JSON file
        metadata_files = list(data_dir.glob('target_crop_info_*.json'))
        if not metadata_files:
            raise FileNotFoundError(f"No metadata file found in {data_dir}")
        if len(metadata_files) > 1:
            raise ValueError(f"Multiple metadata files found in {data_dir}")

        metadata_path = metadata_files[0]
        # Extract aspect ratio from metadata filename (e.g. target_crop_info_26-15.json -> 26-15)
        aspect_ratio = metadata_path.stem.split('_')[-1]

        # Use aspect ratio subfolder for images
        self.image_dir = data_dir / aspect_ratio
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")

        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)

        eval_first_n = eval_first_n if eval_first_n != -1 else len(self.metadata)
        self.metadata = self.metadata[:eval_first_n]

        # Verify all images exist
        for item in self.metadata:
            image_path = self.image_dir / item['file_name']
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")

        self.dummy_prompt = "DUMMY PROMPT"
        self.pre_pad_len = len(self.metadata)
        if pad_to_multiple_of is not None and len(self.metadata) % pad_to_multiple_of != 0:
            # Duplicate the last entry
            self.metadata += [self.metadata[-1]] * (
                pad_to_multiple_of - len(self.metadata) % pad_to_multiple_of
            )

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        """
        Returns:
            dict: A dictionary containing:
                - image: PIL Image
                - caption: str
                - target_bbox: list of int [x1, y1, x2, y2]
                - target_ratio: str
                - type: str
                - origin_size: tuple of int (width, height)
        """
        item = self.metadata[idx]

        # Load image
        image_path = self.image_dir / item['file_name']
        image = Image.open(image_path).convert('RGB')

        # Apply transform if specified
        if self.transform:
            image = self.transform(image)

        return {
            'image': image,
            'prompts': item['caption'],
            'target_bbox': item['target_crop']['target_bbox'],
            'target_ratio': item['target_crop']['target_ratio'],
            'type': item['type'],
            'origin_size': (item['origin_width'], item['origin_height']),
            'idx': idx
        }


class VideoDataset(Dataset):
    """Video dataset with text conditioning support.
    
    This dataset loads video data for training video generation models.
    It supports:
    - Variable-length videos
    - Text conditioning with tokenization
    - Frame subsampling and temporal augmentation
    - Multiple video formats via decord
    
    Args:
        video_paths: List of paths to video files or path to JSON metadata file
        num_frames: Number of frames to sample per video
        frame_size: Target frame size (height, width) or single int for square
        text_encoder: Name/path of text encoder for tokenization (e.g., "t5-base")
        max_text_length: Maximum text sequence length
        frame_stride: Stride for frame sampling (1 = consecutive frames)
        normalize: Whether to normalize frames to [-1, 1]
        augment: Whether to apply data augmentation
        transform: Optional custom transform function
    """
    
    def __init__(
        self,
        video_paths: Union[List[str], str, Path],
        num_frames: int = 64,
        frame_size: Union[int, Tuple[int, int]] = 256,
        text_encoder: Optional[str] = None,
        max_text_length: int = 128,
        frame_stride: int = 1,
        normalize: bool = True,
        augment: bool = False,
        transform: Optional[Any] = None,
    ):
        super().__init__()
        
        if not DECORD_AVAILABLE:
            raise ImportError("decord is required for VideoDataset. Install with: pip install decord")
        
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.normalize = normalize
        self.augment = augment
        self.transform = transform
        self.max_text_length = max_text_length
        
        # Parse frame size
        if isinstance(frame_size, int):
            self.frame_size = (frame_size, frame_size)
        else:
            self.frame_size = frame_size
        
        # Load video metadata
        self.samples = self._load_samples(video_paths)
        
        # Initialize text tokenizer if needed
        self.tokenizer = None
        if text_encoder is not None and TRANSFORMERS_AVAILABLE:
            self.tokenizer = AutoTokenizer.from_pretrained(text_encoder)
            print(f"Loaded text tokenizer: {text_encoder}")
        
        print(
            f"Initialized {self.__class__.__name__} with {len(self.samples)} samples "
            f"({num_frames} frames, {self.frame_size} resolution)"
        )
    
    def _load_samples(self, video_paths: Union[List[str], str, Path]) -> List[Dict[str, Any]]:
        """Load video sample metadata.
        
        Args:
            video_paths: List of video paths or path to JSON metadata file
        
        Returns:
            List of sample dictionaries with 'video_path' and optional 'text'
        """
        samples = []
        
        if isinstance(video_paths, (str, Path)):
            video_paths = Path(video_paths)
            
            # Check if it's a JSON metadata file
            if video_paths.suffix == '.json':
                with open(video_paths, 'r') as f:
                    metadata = json.load(f)
                
                for item in metadata:
                    if isinstance(item, dict):
                        samples.append(item)
                    else:
                        # Assume it's just a path string
                        assert isinstance(item, (str, Path)), f"Invalid item in metadata JSON: {item}"
                        samples.append({'video_path': str(item)})
            
            # Check if it's a directory
            elif video_paths.is_dir():
                video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
                for ext in video_extensions:
                    for video_file in video_paths.rglob(f'*{ext}'):
                        samples.append({'video_path': str(video_file)})
            
            # Single video file
            elif video_paths.is_file():
                samples.append({'video_path': str(video_paths)})
            
            else:
                raise ValueError(f"Invalid video_paths: {video_paths}")
        
        elif isinstance(video_paths, list):
            for item in video_paths:
                if isinstance(item, dict):
                    samples.append(item)
                else:
                    samples.append({'video_path': str(item)})
        
        else:
            raise TypeError(f"Invalid type for video_paths: {type(video_paths)}")
        
        if not samples:
            raise ValueError("No video samples found")
        
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Load a single video sample.
        
        Args:
            idx: Sample index
        
        Returns:
            Dictionary containing:
                - frames: (T, C, H, W) tensor of video frames
                - text: Optional tokenized text (input_ids)
                - text_mask: Optional text attention mask
                - metadata: Dictionary with video info
        """
        sample = self.samples[idx]
        video_path = sample['video_path']
        text = sample.get('text', '')
        
        try:
            # Load video frames
            frames = self._load_video(video_path)
            
            # Apply transform if provided
            if self.transform is not None:
                frames = self.transform(frames)
            
            # Prepare result dictionary
            result = {
                'frames': frames,
                'metadata': {
                    'video_path': video_path,
                    'num_frames': len(frames),
                    'frame_size': self.frame_size,
                }
            }
            
            # Tokenize text if available
            if text and self.tokenizer is not None:
                text_tokens = self.tokenizer(
                    text,
                    max_length=self.max_text_length,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt',
                )
                result['text'] = text_tokens['input_ids'].squeeze(0)
                result['text_mask'] = text_tokens['attention_mask'].squeeze(0)
                result['metadata']['text'] = text
            elif text:
                # Store raw text if no tokenizer
                result['metadata']['text'] = text
            
            return result
        
        except Exception as e:
            print(f"Error loading video {video_path}: {e}")
            # Return a random valid sample instead
            return self.__getitem__((idx + 1) % len(self))
    
    def _load_video(self, video_path: str) -> torch.Tensor:
        """Load video frames from file.
        
        Args:
            video_path: Path to video file
        
        Returns:
            (C, T, H, W) tensor of video frames
        """
        # Initialize video reader
        vr = VideoReader(video_path, ctx=cpu(0))
        total_frames = len(vr)
        
        # Determine frame indices to sample
        frame_indices = self._get_frame_indices(total_frames)
        
        # Load frames
        frames = vr.get_batch(frame_indices).asnumpy()  # (T, H, W, C)
        
        # Convert to torch tensor and rearrange to (T, C, H, W)
        frames = torch.from_numpy(frames).float()
        frames = frames.permute(0, 3, 1, 2)  # (T, C, H, W)
        
        # Resize frames
        if frames.shape[2:] != self.frame_size:
            frames = torch.nn.functional.interpolate(
                frames,
                size=self.frame_size,
                mode='bilinear',
                align_corners=False,
            )
        
        # Normalize to [-1, 1] if requested
        if self.normalize:
            frames = frames / 127.5 - 1.0
        else:
            frames = frames / 255.0
        
        frames = frames.permute(1, 0, 2, 3)  # (C, T, H, W)

        return frames
    
    def _get_frame_indices(self, total_frames: int) -> List[int]:
        """Get frame indices to sample from video.
        
        Args:
            total_frames: Total number of frames in video
        
        Returns:
            List of frame indices
        """
        # Calculate required frames with stride
        required_frames = self.num_frames * self.frame_stride
        
        if required_frames > total_frames:
            # If video is shorter than required, sample with repetition
            # Sample evenly spaced frames
            indices = np.linspace(0, total_frames - 1, self.num_frames).astype(int)
        else:
            # Random start position for temporal augmentation
            if self.augment:
                max_start = total_frames - required_frames
                start_idx = np.random.randint(0, max_start + 1)
            else:
                # Center crop
                start_idx = (total_frames - required_frames) // 2
            
            # Sample frames with stride
            indices = list(range(start_idx, start_idx + required_frames, self.frame_stride))
        
        return indices


def cycle(dl):
    while True:
        for data in dl:
            yield data
