import argparse
import os
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from accelerate import Accelerator
from tqdm import tqdm
from datetime import timedelta
from diffusers.training_utils import free_memory

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))
from dataloader_mp4_dist import BucketedFeatureDataset, BucketedSampler, collate_fn
from src.utils.wan_wrapper import (
    WanVAEWrapper,
    WanTextEncoder,
)


def setup_distributed_env(backend: str = "nccl"):
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    host = os.environ["MASTER_ADDR"]
    port = int(os.environ["MASTER_PORT"])

    if ":" in host:  # IPv6
        init_method = f"tcp://[{host}]:{port}"
    else:  # IPv4
        init_method = f"tcp://{host}:{port}"
    
    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size,
        device_id=local_rank,
        init_method=init_method,
        timeout=timedelta(minutes=30),
    )
    torch.cuda.set_device(local_rank)


def cleanup_distributed_env():
    dist.destroy_process_group()


def main(
    rank,
    world_size,
    global_rank,
    stride,
    batch_size,
    dataloader_num_workers,
    json_file,
    video_folder,
    output_latent_folder,
    pretrained_model_name_or_path,
    resolution,
    single_height,
    single_width,
    latent_window_size: int = 21,
):
    weight_dtype = torch.bfloat16
    device = rank
    seed = 42

    # Load the models
    vae = WanVAEWrapper(pretrained_model_name_or_path)
    text_encoder = WanTextEncoder(pretrained_model_name_or_path)

    vae.eval()
    vae.requires_grad_(False)
    text_encoder.eval()
    text_encoder.requires_grad_(False)

    vae = vae.to(device, dtype=weight_dtype)
    text_encoder = text_encoder.to(device, dtype=weight_dtype)

    single_res = True
    single_length = False
    allowed_lengths = (243, 162, 81)
    base_fps = None

    force_rebuild = False
    
    if dist.get_rank() == 0 and force_rebuild:
        dataset = BucketedFeatureDataset(
            json_files=json_file,
            video_folders=video_folder,
            stride=stride,
            force_rebuild=True,
            resolution=resolution,
            single_res=single_res,
            single_height=single_height,
            single_width=single_width,
            base_fps=base_fps,
            single_length=single_length,
            allowed_lengths=allowed_lengths,
        )
    dist.barrier()
    if dist.get_rank() != 0 or not force_rebuild:
        dataset = BucketedFeatureDataset(
            json_files=json_file,
            video_folders=video_folder,
            stride=stride,
            force_rebuild=False,
            resolution=resolution,
            single_res=single_res,
            single_height=single_height,
            single_width=single_width,
            base_fps=base_fps,
            single_length=single_length,
            allowed_lengths=allowed_lengths,
        )
    
    sampler = BucketedSampler(
        dataset,
        batch_size=batch_size,
        drop_last=False,
        shuffle=True,
        seed=seed,
    )
    dataloader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_fn,
        num_workers=dataloader_num_workers,
        pin_memory=True,
        prefetch_factor=2 if dataloader_num_workers != 0 else None,
        # persistent_workers=True if dataloader_num_workers > 0 else False,
    )

    accelerator = Accelerator()
    dataloader = accelerator.prepare(dataloader)
    print(f"Dataset size: {len(dataset)}, Dataloader batches: {len(dataloader)}")
    print(f"Process index: {accelerator.process_index}, World size: {accelerator.num_processes}")

    sampler.set_epoch(0)
    if rank == 0:
        pbar = tqdm(total=len(dataloader), desc="Processing")
    # dist.barrier()
    for idx, batch in enumerate(dataloader):
        if batch is None or batch["videos"] is None:
            print("None batch, continuing")
            continue
        free_memory()

        valid_indices = []
        valid_uttids = []
        valid_num_frames = []
        valid_heights = []
        valid_widths = []
        valid_videos = []
        valid_prompts = []
        valid_first_frames_images = []

        if batch["uttid"] is None:
            print("None batch, contiuning")
            continue

        for i, (uttid, num_frame, height, width) in enumerate(
            zip(
                batch["uttid"],
                batch["video_metadata"]["num_frames"],
                batch["video_metadata"]["height"],
                batch["video_metadata"]["width"],
            )
        ):
            os.makedirs(output_latent_folder, exist_ok=True)
            output_path = os.path.join(output_latent_folder, f"{uttid}_{num_frame}_{height}_{width}.pt")
            if not os.path.exists(output_path):
                valid_indices.append(i)
                valid_uttids.append(uttid)
                valid_num_frames.append(num_frame)
                valid_heights.append(height)
                valid_widths.append(width)
                valid_videos.append(batch["videos"][i])
                valid_prompts.append(batch["prompts"][i])
                valid_first_frames_images.append(batch["first_frames_images"][i])
            else:
                print(f"skipping {uttid}")

        if not valid_indices:
            print("skipping entire batch!")
            if rank == 0:
                pbar.update(1)
                pbar.set_postfix({"batch": idx})
            continue

        batch = None
        del batch
        free_memory()

        batch = {
            "uttid": valid_uttids,
            "video_metadata": {"num_frames": valid_num_frames, "height": valid_heights, "width": valid_widths},
            "videos": torch.stack(valid_videos),
            "prompts": valid_prompts,
            "first_frames_images": torch.stack(valid_first_frames_images),
        }

        if len(batch["uttid"]) == 0:
            print("All samples in this batch are already processed, skipping!")
            continue
        
        with torch.no_grad():
            # Get Vae feature
            pixel_values = batch["videos"].permute(0, 2, 1, 3, 4).to(dtype=vae.dtype, device=device)

            frame_window_size = (latent_window_size - 1) * 4 + 1
            frame_window_size = min(frame_window_size, pixel_values.shape[2])
            num_chunk_to_encode = pixel_values.shape[2] // frame_window_size

            history_latent_list = []
            for i in range(num_chunk_to_encode):
                start_idx = i * frame_window_size
                end_idx = start_idx + frame_window_size
                cur_pixel_values = pixel_values[:, :, start_idx:end_idx, :, :]
                with torch.no_grad():
                    cur_latent = vae.encode_to_latent(cur_pixel_values)
                history_latent_list.append(cur_latent)
            vae_latents = torch.stack(history_latent_list, dim=1)

            # Encode prompts
            prompts = batch["prompts"]
            prompt_embeds = text_encoder(prompts)['prompt_embeds']

            image_tensor = batch["first_frames_images"]
            images = [transforms.ToPILImage()(x.to(torch.uint8)) for x in image_tensor]

        for (
            uttid,
            num_frame,
            height,
            width,
            cur_vae_latent,
            cur_prompt_embed,
            cur_first_frames_image,
            cur_prompt,
        ) in zip(
            batch["uttid"],
            batch["video_metadata"]["num_frames"],
            batch["video_metadata"]["height"],
            batch["video_metadata"]["width"],
            vae_latents,
            prompt_embeds,
            images,
            prompts,
        ):
            output_path = os.path.join(output_latent_folder, f"{uttid}_{num_frame}_{height}_{width}.pt")
            temp_to_save = {
                "vae_latent": cur_vae_latent.cpu().detach(),
                "prompt_embed": cur_prompt_embed.cpu().detach(),
                "first_frames_image": cur_first_frames_image,
                "prompt_raw": cur_prompt,
            }
            try:
                torch.save(temp_to_save, output_path)
            except Exception:
                continue
            # print(f"save latent to: {output_path}")

        if rank == 0:
            pbar.update(1)
            pbar.set_postfix({"batch": idx})

        pixel_values = None
        prompts = None
        image_tensor = None
        images = None
        vae_latents = None
        vae_latents_2 = None
        image_embeds = None
        prompt_embeds = None
        batch = None
        valid_indices = None
        valid_uttids = None
        valid_num_frames = None
        valid_heights = None
        valid_widths = None
        valid_videos = None
        valid_prompts = None
        valid_first_frames_images = None
        temp_to_save = None

        del pixel_values
        del prompts
        del image_tensor
        del images
        del vae_latents
        del vae_latents_2
        del image_embeds
        del batch
        del valid_indices
        del valid_uttids
        del valid_num_frames
        del valid_heights
        del valid_widths
        del valid_videos
        del valid_prompts
        del valid_first_frames_images
        del temp_to_save

        free_memory()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script for running model training and data processing.")
    parser.add_argument("--dataloader_num_workers", type=int, default=8, help="Number of workers for data loading")
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="Wan2.1-T2V-1.3B", help="Path to the pretrained model")
    parser.add_argument("--dataset_name", type=str, default="demo", help="Name of the dataset to process")
    args = parser.parse_args()

    setup_distributed_env()

    global_rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.cuda.current_device()
    world_size = dist.get_world_size()

    if args.dataset_name == "example":
        base_video_path = "assets/example"
        video_paths = [
            "toy_data",
        ]

        base_output_latent_path = "assets/latents_short"
        output_latent_paths = [
            "toy_data",
        ]

        base_csv_path = "assets/example"
        csv_paths = [
            "toy_data/toy_filter.json",
        ]
    
    elif args.dataset_name == "pku_osp_v4":
        base_video_path = "/efs/public_datasets/pku_osp_dataset"
        video_paths = [
            "istock_v4",
        ]

        base_output_latent_path = "/efs/yukunhuang/dataset/pku_osp_dataset/processed"
        output_latent_paths = [
            "istock_v4/latents-wan21-21_63",
        ]

        base_csv_path = "/efs/public_datasets/pku_osp_dataset"
        csv_paths = [
            "jsons/istock_v4_final_1609738.json",
        ]

    resolutions = [832]
    single_heights = [480]
    single_widths = [832]

    strides = [1]
    batch_sizes = [4]

    for stride, batch_size, csv_path, video_path, output_latent_path, resolution, single_height, single_width in zip(
        strides, batch_sizes, csv_paths, video_paths, output_latent_paths, resolutions, single_heights, single_widths,
    ):
        json_file = os.path.join(base_csv_path, csv_path)
        video_folder = os.path.join(base_video_path, video_path)
        output_latent_folder = os.path.join(base_output_latent_path, output_latent_path)

        main(
            rank=device,
            world_size=world_size,
            global_rank=global_rank,
            stride=stride,
            batch_size=batch_size,
            dataloader_num_workers=args.dataloader_num_workers,
            json_file=json_file,
            video_folder=video_folder,
            output_latent_folder=output_latent_folder,
            pretrained_model_name_or_path=args.pretrained_model_name_or_path,
            resolution=resolution,
            single_height=single_height,
            single_width=single_width,
        )

    dist.barrier()
    dist.destroy_process_group()
