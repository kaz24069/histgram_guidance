# Copyright 2024 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from diffusers.utils.torch_utils import randn_tensor
from diffusers.pipelines.pipeline_utils import DiffusionPipeline, ImagePipelineOutput
from histgram.differentiable_histogram import differentiable_histogram
<<<<<<< HEAD
 #from src.cpg.histgram.differentiable_histogram import differentiable_histogram
=======
>>>>>>> 6581de8582b26b84310b6be70722384c17e73892

class HistgramGuidedDiffusion(DiffusionPipeline):
    r"""
    Pipeline for image generation.

    This model inherits from [`DiffusionPipeline`]. Check the superclass documentation for the generic methods
    implemented for all pipelines (downloading, saving, running on a particular device, etc.).

    Parameters:
        unet ([`UNet2DModel`]):
            A `UNet2DModel` to denoise the encoded image latents.
        scheduler ([`SchedulerMixin`]):
            A scheduler to be used in combination with `unet` to denoise the encoded image. Can be one of
            [`DDPMScheduler`], or [`DDIMScheduler`].
    """

    model_cpu_offload_seq = "unet"

    def __init__(self, unet, scheduler):
        super().__init__()
        self.register_modules(unet=unet, scheduler=scheduler)
    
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
        ref_image: torch.Tensor,
        bins: int=256,
        max_val: float=1,
        min_val: float=0,
        batch_size: int = 1,
        scale_type: str='fixed',
        guidance_scale: float = 1,
        use_grad_norm: bool=False,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        num_inference_steps: int = 1000,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
    ) -> Union[ImagePipelineOutput, Tuple]:
        r"""
        The call function to the pipeline for generation.

        Args:
            ref_images: refference images for histgram
            batch_size (`int`, *optional*, defaults to 1):
                The number of images to generate.
            generator (`torch.Generator`, *optional*):
                A [`torch.Generator`](https://pytorch.org/docs/stable/generated/torch.Generator.html) to make
                generation deterministic.
            num_inference_steps (`int`, *optional*, defaults to 1000):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference.
            output_type (`str`, *optional*, defaults to `"pil"`):
                The output format of the generated image. Choose between `PIL.Image` or `np.array`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~pipelines.ImagePipelineOutput`] instead of a plain tuple.

        Example:

        ```py
        >>> from diffusers import DDPMPipeline

        >>> # load model and scheduler
        >>> pipe = DDPMPipeline.from_pretrained("google/ddpm-cat-256")

        >>> # run pipeline in inference (sample random noise and denoise)
        >>> image = pipe().images[0]

        >>> # save image
        >>> image.save("ddpm_generated_image.png")
        ```

        Returns:
            [`~pipelines.ImagePipelineOutput`] or `tuple`:
                If `return_dict` is `True`, [`~pipelines.ImagePipelineOutput`] is returned, otherwise a `tuple` is
                returned where the first element is a list with the generated images
        """
        # Sample gaussian noise to begin loop
        if isinstance(self.unet.config.sample_size, int):
            image_shape = (
                batch_size,
                self.unet.config.in_channels,
                self.unet.config.sample_size,
                self.unet.config.sample_size,
            )
        else:
            image_shape = (batch_size, self.unet.config.in_channels, *self.unet.config.sample_size)

        if self.device.type == "mps":
            # randn does not work reproducibly on mps
            image = randn_tensor(image_shape, generator=generator, dtype=self.unet.dtype)
            image = image.to(self.device)
        else:
            image = randn_tensor(image_shape, generator=generator, device=self.device, dtype=self.unet.dtype)

        # set step values
        self.scheduler.set_timesteps(num_inference_steps)

        for t in self.progress_bar(self.scheduler.timesteps):
            # 1. predict noise model_output
            noise_pred = self.unet(image, t).sample

            # 2. compute guidance of color palette
            grads = self.cond_fn(image, t, ref_image, bins, max_val, min_val, scale_type, guidance_scale, use_grad_norm)

            # 3. compute previous image: x_t -> x_t-1
            image = self.scheduler.step(noise_pred, t, image, generator=generator).prev_sample + grads

        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).numpy()
        if output_type == "pil":
            image = self.numpy_to_pil(image)

        if not return_dict:
            return (image,)

        return ImagePipelineOutput(images=image)