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

# def soft_kmeans(image: torch.Tensor, k: int=5, beta: float=10.0) -> torch.Tensor:
#     """
#     微分可能なソフトK-meansでカラーパレットを抽出します。
#     画像は(-1, 1)に正規化されていると仮定します。

#     Args:
#         image: (batch_size, channels, height, width)のテンソル (-1, 1)の範囲
#         k: パレットの色数
#         beta: ソフト割り当ての鋭さ

#     Returns:
#         (batch_size, k, channels)のテンソル
#     """
#     # assert torch.all(image >= -1) and torch.all(image <= 1), "image values must be between -1 and 1"

#     batch_size, channels, height, width = image.shape
#     device = image.device

#     # 初期クラスタ中心をランダムに選択 (-1,1)の範囲で初期化するように変更
#     centroids = torch.rand(batch_size, k, channels, device=device) * 2 - 1

#     # ソフト割り当てを計算
#     x = image.view(batch_size, channels, -1).permute(0, 2, 1)
#     for _ in range(10):
#         distances = torch.cdist(x, centroids)
#         assignments = F.softmax(-beta * distances, dim=-1)

#         # クラスタ中心を更新
#         centroids = (assignments.unsqueeze(2) * x.unsqueeze(1)).sum(dim=1) / assignments.sum(dim=1).unsqueeze(2)

#     return centroids

def differentiable_kmeans(image, n_clusters=5, max_iter=100, tolerance=1e-4):
  """
  画像から微分可能なK-Meansを用いてカラーパレットを抽出します。

  Args:
    image: 入力画像 (バッチサイズ, チャンネル数, 高さ, 幅)
    n_clusters: クラスタ数 (カラーパレットのサイズ)
    max_iter: 最大イテレーション数
    tolerance: 収束判定のための閾値
    device: 計算に使用するデバイス

  Returns:
    カラーパレット (バッチサイズ, n_clusters, チャンネル数)
  """
  if image.dim() == 3:
      image = image.unsqueeze(1) # 次元が3の場合は、バッチサイズ次元を追加
  batch_size, channels, height, width = image.shape
  # ピクセルを (B, C, H*W) の形に変換
  pixels = image.view(batch_size, channels, -1).permute(0, 2, 1).contiguous() # (B, H*W, C)

  device = image.device

  # クラスタ中心をランダムに初期化
  initial_centroids_indices = torch.randint(0, pixels.shape[1], (batch_size, n_clusters), device=device)
  centroids = torch.gather(pixels, 1, initial_centroids_indices.unsqueeze(-1).expand(-1, -1, channels))

  for _ in range(max_iter):
    # 各ピクセルとクラスタ中心との距離を計算
    distances = torch.cdist(pixels, centroids)  # (B, H*W, K)

    # 各ピクセルを最も近いクラスタにソフトに割り当て（ソフトミニマムを使用）
    # 温度パラメータを用いてソフトマックスを計算
    temperature = 1.0
    soft_assignments = torch.softmax(-distances / temperature, dim=-1) # (B, H*W, K)

    # クラスタ中心を更新
    new_centroids = torch.bmm(soft_assignments.transpose(1, 2), pixels) / (soft_assignments.sum(dim=1).unsqueeze(-1) + 1e-8)

    # 収束判定
    centroid_diff = torch.norm(new_centroids - centroids, dim=-1).mean()
    if centroid_diff < tolerance:
      break

    centroids = new_centroids

  return centroids

def smooth_histogram(image: torch.Tensor, bins: int=16, sigma: float=0.05) -> torch.Tensor:
    """
    微分可能な平滑化されたヒストグラムを計算します。
    画像は(-1, 1)に正規化されていると仮定します。

    Args:
        image: (batch_size, channels, height, width)のテンソル (-1, 1)の範囲
        bins: ビンの数
        sigma: ガウス関数の標準偏差

    Returns:
        (batch_size, channels, bins)のテンソル
    """
    # assert torch.all(image >= -1) and torch.all(image <= 1), "image values must be between -1 and 1"

    batch_size, channels, height, width = image.shape
    device = image.device

    # ビンの中心を定義 (-1, 1)の範囲
    bin_centers = torch.linspace(-1, 1, bins, device=device)

    # 各ピクセルとビン中心の距離を計算
    x = image.view(batch_size, channels, -1, 1)
    distances = (x - bin_centers).abs()

    # ガウス関数で重みを計算
    weights = torch.exp(-(distances**2) / (2 * sigma**2))

    # 重みを合計してヒストグラムを計算
    histogram = weights.sum(dim=2)

    return histogram


def average_blur(image: torch.Tensor, kernel_size: int=5) -> torch.Tensor:
    """
    微分可能な平均ブラーを適用します。

    Args:
        image: (batch_size, channels, height, width)のテンソル
        kernel_size: カーネルサイズ (奇数である必要があります)

    Returns:
        ぼかし処理後の画像 (batch_size, channels, height, width)のテンソル
    """
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd")

    kernel = torch.ones(1, 1, kernel_size, kernel_size) / (kernel_size * kernel_size)
    kernel = kernel.repeat(image.shape[1], 1, 1, 1).to(image.device)

    padding = kernel_size // 2

    blurred_image = F.conv2d(image, kernel, padding=padding, groups=image.shape[1])
    return blurred_image


def gaussian_blur(image: torch.Tensor, kernel_size: int=5, sigma: float=1.0) -> torch.Tensor:
    """
    微分可能なガウシアンブラーを適用します。

    Args:
        image: (batch_size, channels, height, width)のテンソル
        kernel_size: カーネルサイズ (奇数である必要があります)
        sigma: ガウス分布の標準偏差

    Returns:
        ぼかし処理後の画像 (batch_size, channels, height, width)のテンソル
    """
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd")

    x = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
    gauss = torch.exp(-(x**2) / (2 * sigma**2))
    kernel_1d = gauss / gauss.sum()

    # 1次元カーネルを2次元カーネルに変換
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel_2d = kernel_2d.view(1, 1, kernel_size, kernel_size)
    kernel_2d = kernel_2d.repeat(image.shape[1], 1, 1, 1).to(image.device) # チャンネル数に合わせてカーネルを複製

    # パディングを計算
    padding = kernel_size // 2

    # 畳み込み演算を実行
    blurred_image = F.conv2d(image, kernel_2d, padding=padding, groups=image.shape[1])

    return blurred_image


class ColorPalatteGuidedDiffusion(DiffusionPipeline):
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
        guide_type: str='histgram',
        use_blur: bool=True,
        blur_type: str='gaussian',
        scale_type: str='fixed',
        scale: float=1.0,
        use_grad_norm: bool=1
    ) -> torch.Tensor:
        
        images = images.detach().requires_grad_()
        batch = images.size(0)
        noise_pred = self.unet(images, timestep).sample

        alpha_prod_t = self.scheduler.alphas_cumprod[timestep]
        beta_prod_t = 1 - alpha_prod_t
        x0_pred = (images - beta_prod_t ** (0.5) * noise_pred) / alpha_prod_t ** (0.5)

        if use_blur:
            if blur_type == 'gaussian':
                x0_pred = gaussian_blur(x0_pred)
            elif blur_type == 'average':
                x0_pred = average_blur(x0_pred)
            else:
                raise NotImplementedError

        ref_image = ref_image.unsqueeze(0).detach().requires_grad_() # (1, C, H, W)
        ref_image_batched = ref_image.repeat(batch, 1, 1, 1)  # (N, C, H, W)

        if guide_type == 'histgram':
            ref_palette = smooth_histogram(ref_image_batched)
            target_palette = smooth_histogram(x0_pred)
        elif guide_type == 'kmeans':
            ref_palette = differentiable_kmeans(ref_image_batched)
            target_palette = differentiable_kmeans(x0_pred)
        else:
            raise NotImplementedError

        loss_hist = - torch.nn.functional.mse_loss(ref_palette, target_palette)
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
        batch_size: int = 1,
        guide_type: str='histgram',
        use_blur: bool=True,
        blur_type: str='gaussian',
        scale_type: str='variance',
        guidance_scale: float = 1,
        use_grad_norm: bool=True,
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

        # rescale ref images
        ref_image = 2. * ref_image - 1

        for t in self.progress_bar(self.scheduler.timesteps):
            # 1. predict noise model_output
            noise_pred = self.unet(image, t).sample

            # 2. compute guidance of color palette
            grads = self.cond_fn(image, t, ref_image, guide_type, use_blur, blur_type, scale_type, guidance_scale, use_grad_norm)

            # 3. compute previous image: x_t -> x_t-1
            image = self.scheduler.step(noise_pred, t, image, generator=generator).prev_sample + grads

        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).numpy()
        if output_type == "pil":
            image = self.numpy_to_pil(image)

        if not return_dict:
            return (image,)

        return ImagePipelineOutput(images=image)