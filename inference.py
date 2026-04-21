import argparse
import torch
import os
from omegaconf import OmegaConf
from tqdm import tqdm
from torchvision import transforms
from torchcodec.encoders import VideoEncoder
from einops import rearrange
import torch.distributed as dist
from torch.utils.data import DataLoader, SequentialSampler
from torch.utils.data.distributed import DistributedSampler

from src.pipeline import (
    CausalDiffusionInferencePipeline,
    CausalInferencePipeline,
    BidirectionalDiffusionInferencePipeline,
    BidirectionalInferencePipeline,
)
from src.utils.dataset import TextDataset, TextImagePairDataset
from src.utils.misc import set_seed

from src.utils.memory import get_cuda_free_memory_gb, DynamicSwapInstaller


TEXT_DATASETS = {
    "demo": "data/prompts/demo.txt",
    "causal_forcing_data": "data/prompts/causal_forcing_data.txt",
    "mixkit": "data/prompts/mixkit.txt",
}


def parse_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, help="Path to the config file")
    parser.add_argument("--checkpoint_path", type=str, help="Path to the checkpoint folder")
    parser.add_argument("--output_path", type=str, help="Path to the output folder")
    parser.add_argument("--data_path", type=str, default="data/prompts/demos_causal_forcing_data.txt", help="Path to the dataset")
    parser.add_argument("--num_output_seconds", type=int, default=5, help="Number of seconds of output video")
    parser.add_argument("--num_output_frames", type=int, default=-1, help="Number of overlap latent frames between sliding windows")
    parser.add_argument("--use_ema", action="store_true", help="Whether to use EMA parameters")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--i2v", action="store_true", help="Whether to perform I2V (or T2V by default)")
    parser.add_argument("--test_sample_limit", type=int, default=-1, help="Limit the number of samples to run for testing. -1 means no limit.")

    args, unknown = parser.parse_known_args()

    config = OmegaConf.load("configs/default_config.yaml")
    config = OmegaConf.merge(config, OmegaConf.load(args.config_path))
    config = OmegaConf.merge(config, OmegaConf.create(vars(args)))
    config = OmegaConf.merge(config, OmegaConf.from_dotlist(unknown))

    config_dir, config_filename = os.path.split(args.output_path.rstrip('/'))
    config_dir = os.path.join(config_dir, "configs")
    os.makedirs(config_dir, exist_ok=True)
    OmegaConf.save(config, os.path.join(config_dir, config_filename + ".yaml"))

    OmegaConf.set_struct(config, True)
    return config


def main():
    config = parse_config()

    # Initialize distributed inference
    if "LOCAL_RANK" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(
            backend='nccl',
            rank=rank,
            world_size=world_size,
            device_id=local_rank,
        )
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda")
        local_rank = 0

    gpu = torch.device(f'cuda:{torch.cuda.current_device()}')

    set_seed(config.seed)

    cuda_free_memory = get_cuda_free_memory_gb(gpu)
    low_memory = cuda_free_memory < 40

    if local_rank == 0:
        print(config)
        print(f'Free VRAM {cuda_free_memory} GB')
    
    torch.set_grad_enabled(False)

    # Initialize pipeline
    if hasattr(config, 'denoising_step_list'):
        # Few-step inference
        pipeline = CausalInferencePipeline(config, device=device) if config.causal \
            else BidirectionalInferencePipeline(config, device=device)
    else:
        # Multi-step diffusion inference
        pipeline = CausalDiffusionInferencePipeline(config, device=device) if config.causal\
            else BidirectionalDiffusionInferencePipeline(config, device=device)

    if config.checkpoint_path:
        state_dict = torch.load(config.checkpoint_path, map_location="cpu")
        key = 'generator_ema' if config.use_ema else 'generator'
        gen_sd = state_dict[key]

        try:
            pipeline.generator.load_state_dict(gen_sd)
        except RuntimeError:
            fixed = {}
            for k, v in gen_sd.items():
                if k.startswith("model._fsdp_wrapped_module."):
                    k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
                fixed[k] = v
            pipeline.generator.load_state_dict(fixed, strict=False)

    pipeline = pipeline.to(dtype=torch.bfloat16)
    if low_memory:
        DynamicSwapInstaller.install_model(pipeline.text_encoder, device=gpu)
    else:
        pipeline.text_encoder.to(device=gpu)
    pipeline.generator.to(device=gpu)
    pipeline.vae.to(device=gpu)

    if hasattr(pipeline.generator, "default_frame_size"):
        _, _, frame_height, frame_width = pipeline.generator.default_frame_size
        _, latent_dim, latent_height, latent_width = pipeline.generator.default_latent_size
        fps = pipeline.generator.default_fps
    else:
        # default to Wan2.1 settings if not specified
        frame_height, frame_width = 480, 832
        latent_dim, latent_height, latent_width = 16, 60, 104
        fps = 16
    
    if config.num_output_frames == -1:
        num_output_frames = int(fps * config.num_output_seconds) // 4 + 1
        if num_output_frames % config.num_frame_per_block != 0:
            new_num_output_frames = ((num_output_frames // config.num_frame_per_block) + 1) * config.num_frame_per_block
            print(f"Warning: num_output_frames {num_output_frames} is not divisible by num_frame_per_block {config.num_frame_per_block}. Adjusting num_output_frames to {new_num_output_frames}.")
            num_output_frames = new_num_output_frames
    else:
        num_output_frames = config.num_output_frames

    # Create dataset
    if config.i2v:
        assert not dist.is_initialized(), "I2V does not support distributed inference yet"
        transform = transforms.Compose([
            transforms.Resize((frame_height, frame_width)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
        dataset = TextImagePairDataset(config.data_path, transform=transform, eval_first_n=config.test_sample_limit)
    else:
        if config.data_path.lower().endswith('.txt'):
            prompt_path = config.data_path
        else:
            prompt_path = TEXT_DATASETS.get(config.data_path, os.path.join("data/prompts", config.data_path + ".txt"))
        dataset = TextDataset(prompt_path=prompt_path, max_samples=config.test_sample_limit)
    num_prompts = len(dataset)
    print(f"Number of prompts: {num_prompts}")

    if dist.is_initialized():
        sampler = DistributedSampler(dataset, shuffle=False, drop_last=False)
    else:
        sampler = SequentialSampler(dataset)
    dataloader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=0, drop_last=False)

    # Create output directory (only on main process to avoid race conditions)
    if local_rank == 0:
        os.makedirs(config.output_path, exist_ok=True)

    if dist.is_initialized():
        dist.barrier()

    for i, batch_data in tqdm(enumerate(dataloader), disable=(local_rank != 0)):
        idx = batch_data['idx'].item()

        if isinstance(batch_data, dict):
            batch = batch_data
        elif isinstance(batch_data, list):
            batch = batch_data[0]  # First (and only) item in the batch

        all_video = []
        num_generated_frames = 0  # Number of generated (latent) frames
        
        if config.i2v:
            assert config.num_frame_per_block == 1, "Current I2V only supports the frame-wise model."
            # For image-to-video, batch contains image and caption
            prompt = batch['prompts'][0]  # Get caption from batch
            output_path = os.path.join(config.output_path, f'{prompt[:100]}.mp4')
            if os.path.exists(output_path):
                print('Video has been generated. Pass!')
                continue
            # Process the image
            image = batch['image'].squeeze(0).unsqueeze(0).unsqueeze(2).to(device=device, dtype=torch.bfloat16)

            # Encode the input image as the first latent
            initial_latent = pipeline.vae.encode_to_latent(image).to(device=device, dtype=torch.bfloat16)
            prompts = [prompt] 
            sampled_noise = torch.randn([1, num_output_frames - 1, latent_dim, latent_height, latent_width], device=device, dtype=torch.bfloat16)
        else:
            # For text-to-video, batch is just the text prompt
            prompt = batch['prompts'][0]
            output_path = os.path.join(config.output_path, f'{prompt[:100]}.mp4')
            if os.path.exists(output_path):
                print('Video has been generated. Pass!')
                continue
            extended_prompt = batch['extended_prompts'][0] if 'extended_prompts' in batch else None
            if extended_prompt is not None:
                prompts = [extended_prompt] 
            else:
                prompts = [prompt] 

            initial_latent = None
            sampled_noise = torch.randn([1, num_output_frames, latent_dim, latent_height, latent_width], device=device, dtype=torch.bfloat16)

        # Generate frames
        video, latents = pipeline.inference(
            noise=sampled_noise,
            text_prompts=prompts,
            return_latents=True,
            initial_latent=initial_latent,
        )
        all_video.append(video)
        num_generated_frames += latents.shape[1]

        # Final output video
        video = (255.0 * torch.cat(all_video, dim=1)).byte().cpu()
        output_path = os.path.join(config.output_path, f'{prompt[:100]}.mp4')
        VideoEncoder(video.squeeze(0), frame_rate=fps).to_file(output_path)

        # Clear VAE cache
        pipeline.vae.model.clear_cache()


if __name__ == "__main__":
    main()
