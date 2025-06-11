from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import retrieve_timesteps
from diffusers.pipelines.stable_diffusion.pipeline_output import StableDiffusionPipelineOutput
from diffusers.image_processor import VaeImageProcessor

from histgram.differentiable_histogram import differentiable_histogram

class HistgramGuidedStableDiffusion(StableDiffusionPipeline):
    
    @torch.enable_grad()
    def cond_fn(
        self,
        images: torch.Tensor,
        timestep: torch.Tensor,
        ref_image: torch.Tensor,
        bins: int=256,
        max_val: float=1,
        min_val: float=0,
        scale_type: str='fixed',
        scale: float=1.0,
        use_grad_norm: bool=False
    ) -> torch.Tensor:
        
        images = images.detach().requires_grad_()
        batch = images.size(0)
        noise_pred = self.unet(images, timestep).sample

        alpha_prod_t = self.scheduler.alphas_cumprod[timestep]
        beta_prod_t = 1 - alpha_prod_t
        x0_pred = (images - beta_prod_t ** (0.5) * noise_pred) / alpha_prod_t ** (0.5)
        x0_pred = (x0_pred / 2 + 0.5).clamp(0, 1)

        ref_image = ref_image.unsqueeze(0).detach().requires_grad_() # (1, C, H, W)
        ref_image_batched = ref_image.repeat(batch, 1, 1, 1).clamp(0, 1)  # (N, C, H, W)
        ref_image_batched = ref_image_batched.clamp(0, 1)
        

        x0_histgram = differentiable_histogram(x0_pred, bins, min_val, max_val)
        ref_histgram = differentiable_histogram(ref_image_batched, bins, min_val, max_val)

        loss_hist = - torch.nn.functional.mse_loss(x0_histgram, ref_histgram)
        grads = torch.autograd.grad(loss_hist, images)[0]
        if use_grad_norm:
            # max_grad_values = grads.abs().amax(dim=(1,2,3)).view(-1, 1, 1, 1)
            grads = grads / grads.norm(2) 
        
        if scale_type == 'variance':
            variance = 0
            if self.scheduler.variance_type == "fixed_small_log":
                variance = self.scheduler._get_variance(timestep, predicted_variance=None) 
            elif self.scheduler.variance_type == "learned_range":
                variance = self.scheduler._get_variance(timestep, predicted_variance=None)
                variance = torch.exp(0.5 * variance) 
            else:
                variance = (self.scheduler._get_variance(timestep, predicted_variance=None) ** 0.5)

            if timestep > 0:
                grads = grads * variance

        elif scale_type == 'fixed':
            pass
        else:
            raise NotImplementedError

        return grads * scale

    @torch.no_grad()
    def __call__(
        self,
        prompt: Union[str, List[str]] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 25,
        timesteps: List[int] = None,
        guidance_scale: float = 7.5,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        num_images_per_prompt: Optional[int] = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.FloatTensor] = None,
        output_type: Optional[str] = "pil",
        return_dict: bool = True
    )-> Union[Tuple, StableDiffusionPipelineOutput]:
        
        if isinstance(prompt, str):
            batch_size = 1
        elif isinstance(prompt, list):
            batch_size = len(prompt)
        
        total_bs = batch_size * num_images_per_prompt

        device = self._execution_device
        
        # store attn_mask
        self.attention_store.batch_size = total_bs
        self.attn_mask = torch.zeros((total_bs, *self.attn_res), device=device)
        
        # 0. Default height and width to unet
        height = height or self.unet.config.sample_size * self.vae_scale_factor
        width = width or self.unet.config.sample_size * self.vae_scale_factor

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(
            prompt,
            height,
            width,
            None, # for callback_steps
            negative_prompt
        )

        self._guidance_scale = guidance_scale

        # No Need
        self._clip_skip = None
        self._cross_attention_kwargs = None
        self._interrupt = False

        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]


        # 3. Encode input prompt
        lora_scale = (
            self.cross_attention_kwargs.get("scale", None) if self.cross_attention_kwargs is not None else None
        )

        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt,
            device,
            num_images_per_prompt,
            self.do_classifier_free_guidance,
            negative_prompt,
            prompt_embeds=None,
            negative_prompt_embeds=None,
            lora_scale=lora_scale,
            clip_skip=self.clip_skip,
        )

        # For classifier free guidance, we need to do two forward passes.
        # Here we concatenate the unconditional and text embeddings into a single batch
        # to avoid doing two forward passes
        if self.do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])
        
        # 4. Prepare timesteps
        timesteps, num_inference_steps = retrieve_timesteps(self.scheduler, num_inference_steps, device, timesteps)

        # 5. Prepare latent variables
        num_channels_latents = self.unet.config.in_channels
        latents = self.prepare_latents(
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            latents,
        )

        # # 6. Prepare extra step kwargs. TODO: Logic should ideally just be moved out of the pipeline
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, 0)

        # 6.1 Add image embeds for IP-Adapter
        added_cond_kwargs = None

        # 6.2 Optionally get Guidance Scale Embedding
        timestep_cond = None
        if self.unet.config.time_cond_proj_dim is not None:
            guidance_scale_tensor = torch.tensor(self.guidance_scale - 1).repeat(batch_size * num_images_per_prompt)
            timestep_cond = self.get_guidance_scale_embedding(
                guidance_scale_tensor, embedding_dim=self.unet.config.time_cond_proj_dim
            ).to(device=device, dtype=latents.dtype)

        # 7. Denoising loop
        # num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
        self._num_timesteps = len(timesteps)
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue
                
                # expand the latents if we are doing classifier free guidance
                latent_model_input = torch.cat([latents] * 2) if self.do_classifier_free_guidance else latents
                latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

                # predict the noise residual
                noise_pred = self.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=prompt_embeds,
                    timestep_cond=timestep_cond,
                    cross_attention_kwargs=self.cross_attention_kwargs,
                    added_cond_kwargs=added_cond_kwargs,
                    return_dict=False,
                )[0]

                # perform guidance
                if self.do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)

                # compute the previous noisy sample x_t -> x_t-1
                latents = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]

                # Get attntion mask
                mask_batch = self.attention_store.aggregate_attention(from_where=['up', 'down'])
                self.attn_mask += mask_batch

                progress_bar.update()

        if not output_type == "latent":
            image = self.vae.decode(latents / self.vae.config.scaling_factor, return_dict=False, generator=generator)[
                0
            ]
            image, has_nsfw_concept = self.run_safety_checker(image, device, prompt_embeds.dtype)
        else:
            image = latents
            has_nsfw_concept = None
        
        if has_nsfw_concept is None:
            do_denormalize = [True] * image.shape[0]
        else:
            do_denormalize = [not has_nsfw for has_nsfw in has_nsfw_concept]

        image = self.image_processor.postprocess(image, output_type=output_type, do_denormalize=do_denormalize)

        # Offload all models
        self.maybe_free_model_hooks()

        if not return_dict:
            return (image, has_nsfw_concept)

        return StableDiffusionPipelineOutput(images=image, nsfw_content_detected=has_nsfw_concept)