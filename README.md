## Active Data Augmentation on Generative Models

## Requirements

* Linux and Windows are supported, but we recommend Linux for performance and compatibility reasons.
* High-end NVIDIA GPUs for sampling and training.
* 64-bit Python 3.9 and PyTorch 2.4.1 (or later). See https://pytorch.org for PyTorch install instructions.
* Docker Users:
    - Ensure you have correctly installed the [NVIDIA container runtime](https://docs.docker.com/config/containers/resource_constraints/#gpu).
    - Use the [provided Dockerfile](./Dockerfile) to build an image with the required library dependencies.

## Create enviroments
```.bash
sh docker.build.sh # build docker image
sh docker/run.sh # run dokcer container
# sh docker/exec.sh # Dive into docker container
# sh docker/stop.sh # stop docker container
```

Note: We modified some codes in `diffusers` therefore you don't install original version of `diffusers`. (Our `diffusers` was based on `v0.21.0-release`)

## Preparing datasets


## Training Diffusion models

## Training classifiers

