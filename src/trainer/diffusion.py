import os
import gc
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
import wandb
import time
from typing import Optional, Dict, Any
from einops import rearrange
from torchcodec.encoders import VideoEncoder

from src.model import *
from src.pipeline import (
    CausalDiffusionInferencePipeline,
    CausalInferencePipeline,
)
from src.utils.misc import set_seed
from src.utils.dataset import cycle, ShardingLMDBDataset
from src.utils.distributed import EMA_FSDP, barrier, fsdp_wrap, fsdp_state_dict, launch_distributed_job
from src.utils.logger import setup_logger


class Trainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

        # Step 1: Initialize the distributed training environment (rank, seed, dtype, logging etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        if "RANK" in os.environ:
            distributed_training = True
            launch_distributed_job()
            global_rank = dist.get_rank()
        else:
            distributed_training = False
            global_rank = 0

        self.logger = setup_logger(log_dir=config.log_dir)
        
        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.global_rank = global_rank
        self.is_main_process = global_rank == 0
        self.causal = config.causal
        self.disable_wandb = config.disable_wandb

        # use a random seed for the training
        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            if distributed_training:
                dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()

        set_seed(config.seed + global_rank)

        if self.is_main_process and not self.disable_wandb:
            wandb.login(host=config.wandb_host, key=config.wandb_key)
            wandb.init(
                config=OmegaConf.to_container(config, resolve=True),
                name=config.config_name,
                mode="online",
                entity=config.wandb_entity,
                project=config.wandb_project,
                dir=config.wandb_save_dir,
            )

        self.output_path = config.checkpoint_dir
        self.snapshot_path = config.snapshot_dir

        # Step 2: Initialize the model and optimizer
        model_cls = config.get("model_cls", None)
        if model_cls is not None:
            self.model = eval(model_cls)(config, device=self.device)
        else:
            self.model = FlowMatching(config, device=self.device)

        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy
        )

        if not config.no_visualize or config.load_raw_video:
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)

        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.model.generator.parameters()
             if param.requires_grad],
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )

        # Step 3: Initialize the dataloader
        max_val_pair = dist.get_world_size() * config.val_batch_size if dist.is_initialized() else config.val_batch_size
        dataset = ShardingLMDBDataset(config.data_path, max_pair=int(1e8))
        val_dataset = ShardingLMDBDataset(config.data_path, max_pair=max_val_pair)

        self.dataset = dataset
        sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=True, drop_last=True)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=8,
        )

        self.val_dataset = val_dataset
        val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False, drop_last=False)
        val_dataloader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=config.val_batch_size,
            sampler=val_sampler,
            num_workers=8,
        )

        self.logger.info("DATASET SIZE: %d" % len(dataset))
        self.logger.info("VAL DATASET SIZE: %d" % len(val_dataset))
        self.dataloader = cycle(dataloader)
        self.val_dataloader = cycle(val_dataloader)

        ##############################################################################################################
        # 6. Set up EMA parameter containers
        rename_param = (
            lambda name: name.replace("_fsdp_wrapped_module.", "")
            .replace("_checkpoint_wrapped_module.", "")
            .replace("_orig_mod.", "")
        )
        self.name_to_trainable_params = {}
        for n, p in self.model.generator.named_parameters():
            if not p.requires_grad:
                continue

            renamed_n = rename_param(n)
            self.name_to_trainable_params[renamed_n] = p
        ema_weight = config.ema_weight
        self.generator_ema = None
        if (ema_weight is not None) and (ema_weight > 0.0):
            self.logger.info(f"Setting up EMA with weight {ema_weight}")
            self.generator_ema = EMA_FSDP(self.model.generator, decay=ema_weight)

        ##############################################################################################################
        # 7. (If resuming) Load the model and optimizer, lr_scheduler, ema's statedicts
        if getattr(config, "generator_ckpt", False):
            self.logger.info(f"Loading pretrained generator from {config.generator_ckpt}")
            state_dict = torch.load(config.generator_ckpt, map_location="cpu")
            if "generator" in state_dict:
                state_dict = state_dict["generator"]
                fixed = {}
                for k, v in state_dict.items():
                    if k.startswith("model._fsdp_wrapped_module."):
                        k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
                    fixed[k] = v
                state_dict = fixed
            elif "model" in state_dict:
                state_dict = state_dict["model"]
            elif "generator_ema" in state_dict:
                gen_sd = state_dict["generator_ema"]
                fixed = {}
                for k, v in gen_sd.items():
                    if k.startswith("model._fsdp_wrapped_module."):
                        k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
                    fixed[k] = v
                state_dict = fixed
            self.model.generator.load_state_dict(state_dict, strict=True)

        ##############################################################################################################
        # Let's delete EMA params for early steps to save some computes at training and inference
        if self.step < config.ema_start_step:
            self.generator_ema = None

        self.max_grad_norm = getattr(self.config, "max_grad_norm", 10.0) 
        self.previous_time = None
        self.delta_mean = None
        self.rtf_ema_ratio = getattr(self.config, "rtf_ema_ratio", 0.9)
        self.eval_interval = getattr(self.config, "eval_interval", 0)      # 0 => disable
        self.eval_frames = getattr(self.config, "eval_num_output_frames", 21)
        self.eval_init = getattr(self.config, "eval_num_init_frames", 3)
        self.rtf_single_gpu_batch = getattr(self.config, "rtf_single_gpu_batch", 1)
        self.given_first_chunk = getattr(self.config, "given_first_chunk", True)
        if self.eval_interval:
            self.pipeline = CausalDiffusionInferencePipeline(config, device=self.device)
            self.pipeline.generator = self.model.generator
            self.pipeline.text_encoder = self.model.text_encoder
    
    def save(self):
        self.logger.info("Start gathering distributed model states...")
        generator_state_dict = fsdp_state_dict(self.model.generator)

        if self.config.ema_start_step < self.step:
            state_dict = {
                "generator": generator_state_dict,
                "generator_ema": self.generator_ema.full_state_dict(self.model.generator),
            }
        else:
            state_dict = {
                "generator": generator_state_dict,
            }

        if self.is_main_process:
            save_dir = os.path.join(self.output_path, f"checkpoint_model_{self.step:06d}")
            os.makedirs(save_dir, exist_ok=True)
            torch.save(state_dict, os.path.join(save_dir, "model.pt"))
            self.logger.info("Model saved to %s", os.path.join(save_dir, "model.pt"))

    def save_video_from_latent(self, latent_or_video: torch.Tensor, save_path: str, is_latent: bool = True):
        """
        Args:
            - latent_or_video (torch.Tensor): The input tensor which can be either a latent or a video.
              If it is a video, it should have shape [batch_size, num_frames, num_channels, height, width] and be in the range [0, 1].
            - save_path (str): The path to save the video, should end with .mp4.
            - is_latent (bool): Whether the input tensor is a latent that needs to be decoded by VAE. If False, we will directly save the input tensor as video.
        """
        if is_latent:
            latent_or_video = latent_or_video.to(device=self.device, dtype=self.dtype)
            video = self.model.vae.decode_to_pixel(latent_or_video, use_cache=False)
            video = video * 127.5 + 127.5
        else:
            video = latent_or_video
            video = video * 255.0
        video = video.clamp(0, 255).byte().cpu()
        VideoEncoder(video.squeeze(0), frame_rate=16).to_file(save_path)

    def snapshot(self):
        # Init
        batch = next(self.val_dataloader)
        snapshot_dict = {}
        
        # Get the clean video or latent and the corresponding prompts for this snapshot
        for i in range(len(batch["prompts"])):
            prompt = batch["prompts"][i]
            clean_data = batch["clean_latent"][i:i+1] if "clean_latent" in batch else None
            if clean_data is not None:
                snapshot_dict[f"video_gt-{prompt[:100]}"] = {"data": clean_data, "is_latent": True}
            else:
                frames = batch["frames"][i:i+1]
                raise NotImplementedError("Snapshot for raw frames is not implemented yet. Please check the value range of your videos (should be in [0, 1]).")
        
        # Call the model's snapshot function to save the videos
        if hasattr(self.model, "snapshot"):
            snapshot_dict.update(self.model.snapshot(batch=batch))

        # Save the videos to disk
        save_dir = os.path.join(self.snapshot_path, f"{self.step:06d}")
        if self.is_main_process:
            os.makedirs(save_dir, exist_ok=True)
        barrier()

        for filename, video_info in snapshot_dict.items():
            self.save_video_from_latent(
                latent_or_video=video_info['data'],
                save_path=os.path.join(save_dir, f"{filename}.mp4"),
                is_latent=video_info['is_latent'],
            )
        self.logger.info("Snapshot saved to %s", save_dir)

    def train_one_step(self, batch):
        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        # Step 1: Get the next batch of text prompts
        text_prompts = batch["prompts"]
        if not self.config.load_raw_video:  # precomputed latent
            clean_latent = batch["clean_latent"].to(device=self.device, dtype=self.dtype)
        else:  # encode raw video to latent
            frames = batch["frames"].to(device=self.device, dtype=self.dtype)
           
            with torch.no_grad():
                clean_latent = self.model.vae.encode_to_latent(frames).to(device=self.device, dtype=self.dtype)
        image_latent = clean_latent[:, 0:1,]

        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size

        # Step 2: Extract the conditional infos
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(text_prompts=text_prompts) 
            if not getattr(self, "unconditional_dict", None):
                unconditional_dict = self.model.text_encoder(text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach() for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict  # cache the unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict

        # Step 3: Train the generator
        generator_loss, log_dict = self.model.generator_loss(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            clean_latent=clean_latent,
            initial_latent=image_latent,
        )
        self.generator_optimizer.zero_grad()
        generator_loss.backward()
        generator_grad_norm = self.model.generator.clip_grad_norm_(self.max_grad_norm)
        self.generator_optimizer.step()

        # Increment the step since we finished gradient update
        self.step += 1

        wandb_loss_dict = {
            "generator_loss": generator_loss.item(),
            "generator_grad_norm": generator_grad_norm.item(),
        }

        # Step 4: Logging
        if self.is_main_process:
            if not self.disable_wandb:
                wandb.log(wandb_loss_dict, step=self.step)

        if self.step % self.config.gc_interval == 0:
            self.logger.info("DistGarbageCollector: Running GC.")
            gc.collect()

    def train(self):
        # Sanity check before training
        self.snapshot()

        while True:
            batch = next(self.dataloader)
            self.train_one_step(batch)
            
            if (not self.config.no_save) and self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()
            
            if self.config.snapshot_iters != -1 and (self.step % self.config.snapshot_iters == 0):
                self.snapshot()

            barrier()
            if self.is_main_process:
                current_time = time.time()
                if self.previous_time is None:
                    self.previous_time = current_time
                else:
                    if not self.disable_wandb:
                        wandb.log({"per iteration time": current_time - self.previous_time}, step=self.step)
                    self.previous_time = current_time

            if self.config.max_iters != -1 and self.step >= self.config.max_iters:
                if self.is_main_process:
                    self.logger.info(f"Reached max_iters {self.config.max_iters}, finishing training.")
                break
