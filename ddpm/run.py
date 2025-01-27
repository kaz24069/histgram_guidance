import argparse
from pathlib import Path
import math
from PIL import Image

import torch
from torchvision import transforms
from diffusers.utils import make_image_grid

from pipeline import  ColorPalatteGuidedDiffusion
from color_palatte import load_palette_yaml, palette_to_image

def has_int_squareroot(num):
    return (math.sqrt(num) ** 2) == num

def main(args):

    # load model and scheduler
    pipe = ColorPalatteGuidedDiffusion.from_pretrained("google/ddpm-ema-church-256").to("cuda") # you can replace DDPMPipeline with DDIMPipeline or PNDMPipeline for faster inference

    # open refference images
    cp = load_palette_yaml(f'./src/cpg/ddpm/config/{args.palette}.yaml')
    cp_image = palette_to_image(cp)

    # seed
    generator = torch.Generator().manual_seed(args.seed)

    # PIL to Tensor
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
    cp_image =  transform(cp_image).to("cuda")  # shape: (C, H, W) 

    # run pipeline in inference (sample random noise and denoise)
    images = pipe(
        ref_image = cp_image,
        batch_size = args.batch_size,
        guide_type = args.guide_type,
        use_blur= args.use_blur,
        blur_type = args.blur_type,
        scale_type = args.scale_type,
        guidance_scale =  args.guidance_scale,
        use_grad_norm = args.use_grad_norm,
        generator = generator,
        ).images

    # save image
    if has_int_squareroot(args.batch_size):
        save_path = args.output_dir / f'seed={args.seed}_batch={args.batch_size}_guidance_scale={args.guidance_scale}_guidance_type={args.guide_type}_use_blur={args.use_blur}_blur_type={args.blur_type}_norm={args.use_grad_norm}_scale_type={args.scale_type}.png'
        grid_image = make_image_grid(images, rows=int(math.sqrt(args.batch_size)), cols=int(math.sqrt(args.batch_size)))
        grid_image.save(save_path)
    else:
        raise NotImplementedError

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--output_dir', default='./expr/color/ddpm/', type=str)
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--palette', default='natural', type=str)
    parser.add_argument('--batch_size', default=4, type=int)
    parser.add_argument('--guidance_scale', default=1, type=float)
    parser.add_argument('--guide_type', default='histgram', type=str)
    parser.add_argument('--use_blur', default=0, type=int)
    parser.add_argument('--blur_type', default='gaussian', type=str)
    parser.add_argument('--use_grad_norm', default=1, type=int)
    parser.add_argument('--scale_type', default='variance', type=str)

    args = parser.parse_args()

    args.output_dir = Path(f'{args.output_dir}/{args.palette}')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    main(args)

