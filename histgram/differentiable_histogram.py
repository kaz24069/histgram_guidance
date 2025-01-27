# Load image
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from typing import Optional
import matplotlib.pyplot as plt

def differentiable_histogram(input: torch.Tensor, bins: int = 100, min: Optional[float] = None, max: Optional[float] = None) -> torch.Tensor:
    """ Compute a differentiable histogram of a tensor. 
        The function returns a tensor of shape (batch_size, n_channels, bins) where each value represents the count of values in the input tensor that fall into the corresponding bin.
        Args:
            input (torch.Tensor): Input tensor of shape (batch_size, n_channels, ...)
            bins (int): Number of bins in the histogram.
            min (Optional[float]): Minimum value of the histogram (inclusive). If None, the minimum value of the input tensor is used.
            max (Optional[float]): Maximum value of the histogram (inclusive). If None, the maximum value of the input tensor is used.
        Returns:
            hist (torch.Tensor): Histogram tensor of shape (batch_size, n_channels, bins)
        
        Refferences
            paper: "Learning Deep Embeddings with Histogram Loss", NeurIPS 2016
            code: https://github.com/Yukun-Huang/pytorch-differentiable-histogram/blob/master/differentiable_histogram.py
    """

    # Ensure the input tensor has at least 2 dimensions
    assert input.ndim >= 2
    input = input.view(input.shape[0], input.shape[1], -1)
    batch_size, n_channels, n_values = input.shape

    # Compute the minimum and maximum values of the input tensor
    if min is None:
        min = input.min().item()
    if max is None:
        max = input.max().item()
    
    # Initialize the histogram tensor
    hist = torch.zeros(batch_size, n_channels, bins).to(input.device)

    # Create a table of bin edges
    delta = (max - min) / bins
    BIN_Table = torch.arange(start=0, end=bins+1, step=1) * delta

    # Iterate over each bin
    for dim in range(1, bins-1):
        h_curr = BIN_Table[dim].item()
        h_last = BIN_Table[dim - 1].item()
        h_next = BIN_Table[dim + 1].item()

        # Create masks for values falling into the current bin
        mask_last = ((h_last <= input) & (input < h_curr)).float()
        mask_next = ((h_curr <= input) & (input <= h_next)).float()

        # Accumulate histogram values for the current bin
        hist[:, :, dim] += torch.sum(((input - h_last) * mask_last).view(batch_size, n_channels, -1), dim=-1)
        hist[:, :, dim] += torch.sum(((h_next - input) * mask_next).view(batch_size, n_channels, -1), dim=-1)
    
    # Handle the first bin
    mask = (input < BIN_Table[1]).float()
    hist[:, :, 0] += torch.sum(((BIN_Table[1] - input) * mask).view(batch_size, n_channels, -1), dim=-1)

    # Handle the last bin
    mask = (input >= BIN_Table[bins-1]).float()
    hist[:, :, bins-1] += torch.sum(((input - BIN_Table[bins-1]) * mask).view(batch_size, n_channels, -1), dim=-1)

    # Divide by the bin width
    hist = hist / delta

    # Normalize the histogram
    hist = hist / hist.sum(dim=-1, keepdim=True) * n_values
    
    return hist

def compute_histograms(image_batch, bins, min_val, max_val):
    batch_size, channels, height, width = image_batch.shape
    histograms = torch.zeros((batch_size, channels, bins), dtype=torch.float32) 

    for i in range(batch_size):
        for c in range(channels):
            histograms[i, c] = torch.histc(image_batch[i, c], bins=bins, min=min_val, max=max_val)
    return histograms

if __name__ == '__main__':
    image = Image.open("./src/cpg/sd/SD2_a_photo_of_dog.png")
    transform = transforms.Compose([
        transforms.ToTensor(),  
        transforms.Normalize(0.5, 0.5) 
    ])
    image_tensor = transform(image)
    image_batch = image_tensor[None,...]
    image_batch.requires_grad_()
    print(image_batch.size())

    bins = 256
    min_val = -1.
    max_val = 1.
    histograms = compute_histograms(image_batch, bins, min_val, max_val)
    print(histograms.size())
    print(histograms)

    hist_differentiable = differentiable_histogram(image_batch, bins, min_val, max_val)
    print(hist_differentiable.size())
    print(hist_differentiable)


    # loss = torch.nn.functional.mse_loss(hist_differentiable, hist_differentiable)
    # loss.backward()
    # print('grad.mean: ', image_batch.grad.mean())

    # Show
    plt.figure()
    plt.subplot(121)
    plt.plot(histograms[0,0,:].detach().numpy())
    plt.title('Standard Histogram')
    plt.subplot(122)
    plt.plot(hist_differentiable[0,0,:].detach().numpy())
    plt.title('Differentiable Histogram')

    plt.savefig('src/cpg/histgram/result.png')
    plt.show()