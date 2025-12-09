import argparse
import os
from pathlib import Path
import math
import sys

import torch
from torchvision import transforms
from diffusers.utils import make_image_grid

from pipeline import  HistgramGuidedDiffusion


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))
from color_palatte.color_palatte import load_palette_yaml, palette_to_image

def has_int_squareroot(num):
    return (math.sqrt(num) ** 2) == num

def main(args):

    # load model and scheduler
    pipe = HistgramGuidedDiffusion.from_pretrained("google/ddpm-ema-church-256").to("cuda") # you can replace DDPMPipeline with DDIMPipeline or PNDMPipeline for faster inference

    # open refference images
    cp = load_palette_yaml(args.color_palatte)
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
        bins = args.bins,
        max_val = args.max_val,
        min_val = args.min_val,
        batch_size = args.batch_size,
        scale_type = args.scale_type,
        guidance_scale =  args.guidance_scale,
        use_grad_norm = args.use_grad_norm,
        generator = generator,
        num_inference_steps = args.num_inference_steps
        ).images

    # save image
    for i, image in enumerate(images):
    # 各画像のファイル名を指定
    # オリジナルのファイル名から関連情報を含めることができます
        save_path = args.output_dir / f'seed={args.seed}_guidance_scale={args.guidance_scale}_bins={args.bins}_norm={args.use_grad_norm}_scale_type={args.scale_type}_image_{i:03d}.png'
        image.save(save_path)
    #if has_int_squareroot(args.batch_size):
    #    save_path = args.output_dir / f'seed={args.seed}_batch={args.batch_size}_guidance_scale={args.guidance_scale}_bins={args.bins}_norm={args.use_grad_norm}_scale_type={args.scale_type}.png'
    #    grid_image = make_image_grid(images, rows=int(math.sqrt(args.batch_size)), cols=int(math.sqrt(args.batch_size)))
    #    grid_image.save(save_path)
    #else:
    #    raise NotImplementedError

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--output_dir', default='./expr/color/hist_ddpm/', type=str)
    parser.add_argument('--color_palatte', default='config/greyandblue.yaml')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--palette', default='greyandblue', type=str)
    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--bins', default=256, type=int)
    parser.add_argument('--max_val', default=1, type=float)
    parser.add_argument('--min_val', default=0, type=float)
    parser.add_argument('--guidance_scale', default=10, type=float)
    parser.add_argument('--use_grad_norm', default=1, type=int)
    parser.add_argument('--scale_type', default='variance', type=str)
    parser.add_argument('--num_inference_steps', default=25, type=int)

    args = parser.parse_args()

    args.output_dir = Path(f'{args.output_dir}/{args.palette}')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    main(args)

