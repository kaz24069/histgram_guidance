import torch
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_histgram import HistgramGuidedStableDiffusionPipeline
from diffusers import DDIMScheduler
from src.cpg.hist_ddpm.color_palatte import load_palette_yaml, palette_to_image
from torchvision import transforms


model_id = "stabilityai/stable-diffusion-2-1-base"
prompt = "a photo of dog"
height = 512
width = 512
seed = 42

# seed
# generator = torch.Generator().manual_seed(seed)
g = [torch.Generator(device="cuda").manual_seed(seed)]

# Use the Euler scheduler here instead
scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")
pipe = HistgramGuidedStableDiffusionPipeline.from_pretrained(model_id, scheduler=scheduler, torch_dtype=torch.float32)
pipe = pipe.to("cuda:0")

# open refference images
target = load_palette_yaml(f'./src/cpg/hist_ddpm/config/natural.yaml')
target_image = palette_to_image(target, height, width)
transform = transforms.Compose([
        transforms.ToTensor(),
    ])
target_image =  transform(target_image).to("cuda:0")  # shape: (C, H, W) 

image = pipe(target_image, prompt, height, width, hg_scale=20., generator=g).images[0]
    
image.save("./src/cpg/hist_sd/SD2_a_photo_of_dog_histgram_20..png")