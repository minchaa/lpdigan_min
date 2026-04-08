import torch
import torchvision.utils as vutils


def denormalize(tensor):
    """Convert from [-1, 1] to [0, 1]."""
    return (tensor + 1.0) / 2.0


def make_grid_images(x1, x2, x3, y, fake, nrow=4):
    """Create a comparison grid: template | background | style | real | fake."""
    n = min(x1.size(0), nrow)
    rows = []
    for i in range(n):
        rows.extend([
            denormalize(x1[i]),
            denormalize(x2[i]),
            denormalize(x3[i]),
            denormalize(y[i]),
            denormalize(fake[i]),
        ])
    grid = vutils.make_grid(rows, nrow=5, normalize=False, padding=2)
    return grid
