import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler

model_id = "stabilityai/stable-diffusion-2-1-base"

# Use the Euler scheduler here instead
scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")
pipe = StableDiffusionPipeline.from_pretrained(model_id, scheduler=scheduler, torch_dtype=torch.float32)
pipe = pipe.to("cuda:1")

# prompt = "a photo of dog"
prompt = "a photo of dog"
image = pipe(prompt).images[0]
    
image.save("./src/cpg/sd/SD2_a_photo_of_dog.png")