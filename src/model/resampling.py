import os
from typing import List, Tuple, Optional
import torch
from tqdm import tqdm
import numpy as np
from einops import rearrange
import logging

from .base import BaseModel
from src.pipeline import (
    BidirectionalDiffusionInferencePipeline,
    CausalDiffusionInferencePipeline,
)
from src.utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper
from src.wan.utils.fm_solvers import FlowDPMSolverMultistepScheduler, get_sampling_sigmas, retrieve_timesteps
from src.wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler


def sample_logit_normal(mu: float = 0.0, log_std: float = 0.0):
    std = np.exp(log_std)
    eps = np.random.randn()
    z = mu + std * eps
    x = 1 / (1 + np.exp(-z))
    return x


def sample_shift_timestep(s: float = 0.6):
    t_s = sample_logit_normal()
    t_s = s * t_s / (1 + (s - 1) * t_s)
    return t_s


class ResamplingForcing(BaseModel):
    def __init__(self, args, device):
        """
        Initialize the Diffusion loss module.
        """
        super().__init__(args, device)
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block
        self.independent_first_frame = getattr(args, "independent_first_frame", False)
        if self.independent_first_frame:
            self.generator.model.independent_first_frame = True

        if args.gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()

        # Step 2: Initialize all hyperparameters
        self.num_train_timestep = args.num_train_timestep
        self.min_step = int(0.02 * self.num_train_timestep)
        self.max_step = int(0.98 * self.num_train_timestep)
        self.guidance_scale = args.guidance_scale
        self.timestep_shift = getattr(args, "timestep_shift", 1.0)
        self.teacher_forcing = getattr(args, "teacher_forcing", False)
        
        # Step 3: Initialize KV cache and cross attention cache
        self.kv_cache_pos = None
        self.kv_cache_neg = None
        self.crossattn_cache_pos = None
        self.crossattn_cache_neg = None
        self.local_attn_size = self.generator.model.local_attn_size

        # Scheduler parameters for resampling
        self.num_train_timesteps = args.num_train_timestep
        self.sampling_steps = 50
        self.sample_solver = 'unipc'
        self.shift = args.timestep_shift
        self.shift_for_resampling = 0.6
        self.resample_with_cfg = getattr(args, "resample_with_cfg", True)
        self.resample_with_same_t = getattr(args, "resample_with_same_t", False)
        logging.info(f"CFG for resampling: {self.resample_with_cfg}")
        logging.info(f"Same t for resampling: {self.resample_with_same_t}")

        # Hardcoded for Wan2.1-1.3B model, can be made configurable if needed
        self.num_transformer_blocks = 30
        self.frame_seq_length = 1560

    def _initialize_models(self, args, device):
        is_causal = args.causal
        self.generator = WanDiffusionWrapper(**getattr(args, "model_kwargs", {}), is_causal=is_causal)
        self.generator.model.requires_grad_(True)

        self.text_encoder = WanTextEncoder()
        self.text_encoder.requires_grad_(False)

        self.vae = WanVAEWrapper()
        self.vae.requires_grad_(False)
        
        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)

        if args.checkpoint_path:
            state_dict = torch.load(args.checkpoint_path, map_location="cpu")
            key = 'generator_ema' if args.get('use_ema', False) else 'generator'
            gen_sd = state_dict[key]

            try:
                self.generator.load_state_dict(gen_sd)
            except RuntimeError:
                fixed = {}
                for k, v in gen_sd.items():
                    if k.startswith("model._fsdp_wrapped_module."):
                        k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
                    fixed[k] = v
                self.generator.load_state_dict(fixed, strict=False)
            
            logging.info(f"Successfully loaded pre-trained checkpoints from {args.checkpoint_path}.")

    def _initialize_inference_pipeline(self):
        """
        Lazy initialize the inference pipeline during the first backward simulation run.
        Here we encapsulate the inference code with a model-dependent outside function.
        We pass our FSDP-wrapped modules into the pipeline to save memory.
        """
        if self.args.causal:
            inference_pipeline = CausalDiffusionInferencePipeline
        else:
            inference_pipeline = BidirectionalDiffusionInferencePipeline

        self.inference_pipeline = inference_pipeline(
            args=self.args,
            device=self.device,
            generator=self.generator,
            text_encoder=self.text_encoder,
            vae=self.vae,
        )

    def _initialize_kv_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU KV cache for the Wan model.
        """
        kv_cache_pos = []
        kv_cache_neg = []
        if self.local_attn_size != -1:
            # Use the local attention size to compute the KV cache size
            kv_cache_size = self.local_attn_size * self.frame_seq_length
        else:
            # Use the default KV cache size
            kv_cache_size = 21 * 1560  # local_attn_size * frame_seq_length, hardcoded for Wan2.1-1.3B model

        for _ in range(self.num_transformer_blocks):
            kv_cache_pos.append({
                "k": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device)
            })
            kv_cache_neg.append({
                "k": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device)
            })

        self.kv_cache_pos = kv_cache_pos  # always store the clean cache
        self.kv_cache_neg = kv_cache_neg  # always store the clean cache

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU cross-attention cache for the Wan model.
        """
        crossattn_cache_pos = []
        crossattn_cache_neg = []
        for _ in range(self.num_transformer_blocks):
            crossattn_cache_pos.append({
                "k": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "is_init": False
            })
            crossattn_cache_neg.append({
                "k": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "is_init": False
            })

        self.crossattn_cache_pos = crossattn_cache_pos  # always store the clean cache
        self.crossattn_cache_neg = crossattn_cache_neg  # always store the clean cache

    def _initialize_sample_scheduler(self, noise, sampling_steps=-1):
        if sampling_steps == -1:
            sampling_steps = self.sampling_steps
        if self.sample_solver == 'unipc':
            sample_scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=self.num_train_timesteps,
                shift=1,
                use_dynamic_shifting=False)
            sample_scheduler.set_timesteps(
                sampling_steps, device=noise.device, shift=self.shift)
            self.timesteps = sample_scheduler.timesteps
        elif self.sample_solver == 'dpm++':
            sample_scheduler = FlowDPMSolverMultistepScheduler(
                num_train_timesteps=self.num_train_timesteps,
                shift=1,
                use_dynamic_shifting=False)
            sampling_sigmas = get_sampling_sigmas(sampling_steps, self.shift)
            self.timesteps, _ = retrieve_timesteps(
                sample_scheduler,
                device=noise.device,
                sigmas=sampling_sigmas)
        else:
            raise NotImplementedError("Unsupported solver.")
        return sample_scheduler

    @torch.no_grad()
    def resample_latent_onestep(
        self,
        clean_latent: torch.Tensor,
        noise: torch.Tensor,
        conditional_dict: dict,
        unconditional_dict: dict,
        initial_latent: Optional[torch.Tensor] = None,
        start_frame_index: Optional[int] = 0,
        enable_cfg: bool = True,
    ) -> torch.Tensor:
        """Resample the clean latents for error simulation.
        Input:
            - clean_latent: a tensor containing the clean latents [B, F, C, H, W].
        Output:
            - clean_latent_aug: a tensor containing the resampled clean latents [B, F, C, H, W].
        """
        batch_size, num_frames, num_channels, height, width = noise.shape
        if not self.independent_first_frame or (self.independent_first_frame and initial_latent is not None):
            # If the first frame is independent and the first frame is provided, then the number of frames in the
            # noise should still be a multiple of num_frame_per_block
            assert num_frames % self.num_frame_per_block == 0
            num_blocks = num_frames // self.num_frame_per_block
        elif self.independent_first_frame and initial_latent is None:
            # Using a [1, 4, 4, 4, 4, 4] model to generate a video without image conditioning
            assert (num_frames - 1) % self.num_frame_per_block == 0
            num_blocks = (num_frames - 1) // self.num_frame_per_block
        num_input_frames = initial_latent.shape[1] if initial_latent is not None else 0
        num_output_frames = num_frames + num_input_frames  # add the initial latent frames

        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=noise.device,
            dtype=noise.dtype
        )

        # Step 1: Initialize KV cache to all zeros
        if self.kv_cache_pos is None or self.kv_cache_pos[0]["k"].shape[0] != batch_size:
            self._initialize_kv_cache(
                batch_size=batch_size,
                dtype=noise.dtype,
                device=noise.device
            )
            self._initialize_crossattn_cache(
                batch_size=batch_size,
                dtype=noise.dtype,
                device=noise.device
            )
        else:
            # reset cross attn cache
            for block_index in range(self.num_transformer_blocks):
                self.crossattn_cache_pos[block_index]["is_init"] = False
                self.crossattn_cache_neg[block_index]["is_init"] = False
            # reset kv cache
            for block_index in range(len(self.kv_cache_pos)):
                self.kv_cache_pos[block_index]["global_end_index"] = torch.tensor([0], dtype=torch.long, device=noise.device)
                self.kv_cache_pos[block_index]["local_end_index"] = torch.tensor([0], dtype=torch.long, device=noise.device)
                self.kv_cache_neg[block_index]["global_end_index"] = torch.tensor([0], dtype=torch.long, device=noise.device)
                self.kv_cache_neg[block_index]["local_end_index"] = torch.tensor([0], dtype=torch.long, device=noise.device)

        # Step 2: Cache context feature
        current_start_frame = start_frame_index
        cache_start_frame = 0
        if initial_latent is not None:
            timestep = torch.ones([batch_size, 1], device=noise.device, dtype=torch.int64) * 0
            if self.independent_first_frame:
                # Assume num_input_frames is 1 + self.num_frame_per_block * num_input_blocks
                assert (num_input_frames - 1) % self.num_frame_per_block == 0
                num_input_blocks = (num_input_frames - 1) // self.num_frame_per_block
                output[:, :1] = initial_latent[:, :1]
                self.generator(
                    noisy_image_or_video=initial_latent[:, :1],
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache_pos,
                    crossattn_cache=self.crossattn_cache_pos,
                    current_start=current_start_frame * self.frame_seq_length,
                    cache_start=cache_start_frame * self.frame_seq_length
                )
                self.generator(
                    noisy_image_or_video=initial_latent[:, :1],
                    conditional_dict=unconditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache_neg,
                    crossattn_cache=self.crossattn_cache_neg,
                    current_start=current_start_frame * self.frame_seq_length,
                    cache_start=cache_start_frame * self.frame_seq_length
                )
                current_start_frame += 1
                cache_start_frame += 1
            else:
                # Assume num_input_frames is self.num_frame_per_block * num_input_blocks
                assert num_input_frames % self.num_frame_per_block == 0
                num_input_blocks = num_input_frames // self.num_frame_per_block

            for block_index in range(num_input_blocks):
                current_ref_latents = initial_latent[:, cache_start_frame:cache_start_frame + self.num_frame_per_block]
                output[:, cache_start_frame:cache_start_frame + self.num_frame_per_block] = current_ref_latents
                self.generator(
                    noisy_image_or_video=current_ref_latents,
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache_pos,
                    crossattn_cache=self.crossattn_cache_pos,
                    current_start=current_start_frame * self.frame_seq_length,
                    cache_start=cache_start_frame * self.frame_seq_length
                )
                self.generator(
                    noisy_image_or_video=current_ref_latents,
                    conditional_dict=unconditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache_neg,
                    crossattn_cache=self.crossattn_cache_neg,
                    current_start=current_start_frame * self.frame_seq_length,
                    cache_start=cache_start_frame * self.frame_seq_length
                )
                current_start_frame += self.num_frame_per_block
                cache_start_frame += self.num_frame_per_block

        # Step 3: Temporal denoising loop
        all_num_frames = [self.num_frame_per_block] * num_blocks
        if self.independent_first_frame and initial_latent is None:
            all_num_frames = [1] + all_num_frames
        
        # disable = dist.is_initialized() and dist.get_rank() != 0
        with tqdm(total=sum(all_num_frames), disable=True) as pbar:
            if self.resample_with_same_t:
                t_s = sample_shift_timestep(s=self.shift_for_resampling)

            for i, current_num_frames in enumerate(all_num_frames):
                pbar.set_description(f"Resampling latent frames")
                pbar.update(current_num_frames)

                # Step 3.0: Randomly sample a timestep for resampling and compute the noisy latents as model inputs
                if not self.resample_with_same_t:
                    t_s = sample_shift_timestep(s=self.shift_for_resampling)
                
                noisy_input = noise[:, cache_start_frame - num_input_frames:cache_start_frame - num_input_frames + current_num_frames]
                clean_input = clean_latent[:, cache_start_frame - num_input_frames:cache_start_frame - num_input_frames + current_num_frames]
                latents = (1 - t_s) * clean_input + t_s * noisy_input

                # Step 3.1: Spatial denoising loop
                t = int(self.num_train_timesteps * t_s)

                latent_model_input = latents
                timestep = t * torch.ones([batch_size, current_num_frames], device=noise.device, dtype=torch.float32)

                if enable_cfg:
                    flow_pred_cond, _ = self.generator(
                        noisy_image_or_video=latent_model_input,
                        conditional_dict=conditional_dict,
                        timestep=timestep,
                        kv_cache=self.kv_cache_pos,
                        crossattn_cache=self.crossattn_cache_pos,
                        current_start=current_start_frame * self.frame_seq_length,
                        cache_start=cache_start_frame * self.frame_seq_length
                    )
                    flow_pred_uncond, _ = self.generator(
                        noisy_image_or_video=latent_model_input,
                        conditional_dict=unconditional_dict,
                        timestep=timestep,
                        kv_cache=self.kv_cache_neg,
                        crossattn_cache=self.crossattn_cache_neg,
                        current_start=current_start_frame * self.frame_seq_length,
                        cache_start=cache_start_frame * self.frame_seq_length
                    )
                    flow_pred = flow_pred_uncond + self.args.guidance_scale * (flow_pred_cond - flow_pred_uncond)
                else:
                    flow_pred, _ = self.generator(
                        noisy_image_or_video=latent_model_input,
                        conditional_dict=conditional_dict,
                        timestep=timestep,
                        kv_cache=self.kv_cache_pos,
                        crossattn_cache=self.crossattn_cache_pos,
                        current_start=current_start_frame * self.frame_seq_length,
                        cache_start=cache_start_frame * self.frame_seq_length
                    )
                
                latents = self.generator._convert_flow_pred_to_x0(
                    flow_pred=flow_pred.flatten(0, 1),
                    xt=latent_model_input.flatten(0, 1),
                    timestep=timestep.flatten(0, 1)
                ).unflatten(0, flow_pred.shape[:2])

                # Step 3.2: record the model's output
                output[:, cache_start_frame:cache_start_frame + current_num_frames] = latents

                # Step 3.3: rerun with timestep zero to update KV cache using clean context
                if enable_cfg:
                    self.generator(
                        noisy_image_or_video=latents,
                        conditional_dict=conditional_dict,
                        timestep=timestep * 0,
                        kv_cache=self.kv_cache_pos,
                        crossattn_cache=self.crossattn_cache_pos,
                        current_start=current_start_frame * self.frame_seq_length,
                        cache_start=cache_start_frame * self.frame_seq_length
                    )
                    self.generator(
                        noisy_image_or_video=latents,
                        conditional_dict=unconditional_dict,
                        timestep=timestep * 0,
                        kv_cache=self.kv_cache_neg,
                        crossattn_cache=self.crossattn_cache_neg,
                        current_start=current_start_frame * self.frame_seq_length,
                        cache_start=cache_start_frame * self.frame_seq_length
                    )
                else:
                    self.generator(
                        noisy_image_or_video=latents,
                        conditional_dict=conditional_dict,
                        timestep=timestep * 0,
                        kv_cache=self.kv_cache_pos,
                        crossattn_cache=self.crossattn_cache_pos,
                        current_start=current_start_frame * self.frame_seq_length,
                        cache_start=cache_start_frame * self.frame_seq_length
                    )

                # Step 3.4: update the start and end frame indices
                current_start_frame += current_num_frames
                cache_start_frame += current_num_frames
        
        return output

    @torch.no_grad()
    def snapshot(self, batch: dict):
        # Initialize the snapshot dict
        snapshot_dict = {}
        text_prompts = batch["prompts"]
        
        clean_latent = batch.get("clean_latent", None)
        if clean_latent is None:  # encode raw video to latent
            frames = batch["frames"].to(device=self.device, dtype=self.dtype)
            clean_latent = self.vae.encode_to_latent(frames)
        clean_latent = clean_latent.to(device=self.device, dtype=self.dtype)

        # Generation
        if self.inference_pipeline is None:
            self._initialize_inference_pipeline()

        shape = list(clean_latent.shape)
        shape[1] *= 2  # double the number of frames for generation
        video = self.inference_pipeline.inference(
            noise=torch.randn(shape, device=clean_latent.device, dtype=clean_latent.dtype),
            text_prompts=text_prompts,
            return_latents=False,
        )
        for i in range(len(text_prompts)):
            prompt = text_prompts[i]
            snapshot_dict[f"video_gen-{prompt[:100]}"] = {
                "data": video[i:i+1].detach(),
                "is_latent": False,
            }
        
        # Resampling
        batch_size = len(text_prompts)
        conditional_dict = self.text_encoder(text_prompts=text_prompts) 
        unconditional_dict = self.text_encoder(text_prompts=[self.args.negative_prompt] * batch_size)
        resampled_latent = self.resample_latent_onestep(
            clean_latent=clean_latent,
            noise=torch.randn_like(clean_latent),
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            enable_cfg=self.resample_with_cfg,  # use CFG for resampling?
        )
        for i in range(len(batch["prompts"])):
            prompt = batch["prompts"][i]
            snapshot_dict[f"video_resampled-{prompt[:100]}"] = {
                "data": resampled_latent[i:i+1].detach(),
                "is_latent": True,
            }
        
        # Return
        return snapshot_dict

    def generator_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        initial_latent: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute the flow matching loss for video generation.
        The model is trained to predict the noise or flow from noisy latents.
        Input:
            - image_or_video_shape: a list containing the shape of the image or video [B, F, C, H, W].
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - clean_latent: a tensor containing the clean latents [B, F, C, H, W].
            - initial_latent: optional tensor containing the initial latents.
        Output:
            - loss: a scalar tensor representing the generator loss.
            - log_dict: a dictionary containing the intermediate tensors for logging.
        """
        noise = torch.randn_like(clean_latent)
        batch_size, num_frame = image_or_video_shape[:2]

        # Step 2: Randomly sample a timestep and add noise to denoiser inputs
        index = self._get_timestep(
            0,
            self.scheduler.num_train_timesteps,
            image_or_video_shape[0],
            image_or_video_shape[1],
            self.num_frame_per_block,
            uniform_timestep=False,
        )
        timestep = self.scheduler.timesteps[index].to(dtype=self.dtype, device=self.device)
        noisy_latents = self.scheduler.add_noise(
            clean_latent.flatten(0, 1),
            noise.flatten(0, 1),
            timestep.flatten(0, 1),
        ).unflatten(0, (batch_size, num_frame))
        training_target = self.scheduler.training_target(clean_latent, noise, timestep)

        # Step 3: Resample clean latents for error simulation
        clean_latent_aug = self.resample_latent_onestep(
            clean_latent=clean_latent,
            noise=torch.randn_like(clean_latent),
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            enable_cfg=self.resample_with_cfg,  # use CFG for resampling?
        )
        timestep_clean_aug = None

        # Compute loss
        flow_pred, x0_pred = self.generator(
            noisy_image_or_video=noisy_latents,
            conditional_dict=conditional_dict,
            timestep=timestep,
            clean_x=clean_latent_aug,
            aug_t=timestep_clean_aug,
        )
        # loss = torch.nn.functional.mse_loss(flow_pred.float(), training_target.float())
        loss = torch.nn.functional.mse_loss(flow_pred.float(), training_target.float(), reduction='none').mean(dim=(2, 3, 4))
        loss = loss * self.scheduler.training_weight(timestep).unflatten(0, (batch_size, num_frame))
        loss = loss.mean()

        log_dict = {
            "x0": clean_latent.detach(),
            "x0_pred": x0_pred.detach()
        }
        return loss, log_dict
