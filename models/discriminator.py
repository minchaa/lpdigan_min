import torch
import torch.nn as nn


class Discriminator(nn.Module):
    """PatchGAN Discriminator for LPDi GAN.

    Produces a 32x32 patch output where each value classifies whether
    the corresponding patch of the input image is real or synthetic.
    """

    def __init__(self, ndf=64):
        super().__init__()
        self.model = nn.Sequential(
            # Layer 1: no BN on first layer
            nn.Conv2d(3, ndf, 4, stride=2, padding=1),       # 3->64, 256->128
            nn.LeakyReLU(0.2, inplace=True),

            # Layer 2
            nn.Conv2d(ndf, ndf * 2, 4, stride=2, padding=1),  # 64->128, 128->64
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # Layer 3
            nn.Conv2d(ndf * 2, ndf * 4, 4, stride=2, padding=1),  # 128->256, 64->32
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # Output layer: 1-channel patch map
            nn.Conv2d(ndf * 4, 1, 3, stride=1, padding=1),   # 256->1, 32->32
            nn.Sigmoid(),
        )

    def forward(self, x):
        """
        Args:
            x: Input image (B, 3, 256, 256)
        Returns:
            Patch classification map (B, 1, 32, 32)
        """
        return self.model(x)
