import torch
from diffusers import StableDiffusionXLPipeline, DDIMScheduler

model_id = "stabilityai/stable-diffusion-xl-base-1.0"

# Use the Euler scheduler here instead
scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")
pipe = StableDiffusionXLPipeline.from_pretrained(model_id, scheduler=scheduler, torch_dtype=torch.float32)
pipe = pipe.to("cuda:1")

prompt = "a photo of dog"
image = pipe(prompt).images[0]
    
image.save("./src/cpg/sd/SDXL_dog.png")