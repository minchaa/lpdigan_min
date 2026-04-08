import torch
import torch.nn as nn
from .blocks import DownBlock


class LPSEModule(nn.Module):
    """LP Style Extraction Module.

    Simple sequential downsampling to extract style features from the original LP.
    Produces 4 feature maps at different scales to fuse with the encoder.
    """

    def __init__(self, ngf=64):
        super().__init__()
        self.initial_conv = nn.Sequential(
            nn.Conv2d(3, ngf, 7, stride=1, padding=3),
            nn.BatchNorm2d(ngf),
            nn.ReLU(inplace=True),
        )
        # 4 stages of downsampling
        self.down1 = DownBlock(ngf, ngf)          # 64 -> 64, 256->128
        self.down2 = DownBlock(ngf, ngf * 2)      # 64 -> 128, 128->64
        self.down3 = DownBlock(ngf * 2, ngf * 4)  # 128 -> 256, 64->32
        self.down4 = DownBlock(ngf * 4, ngf * 8)  # 256 -> 512, 32->16

    def forward(self, x3):
        """
        Args:
            x3: LP style input (B, 3, 256, 256)
        Returns:
            list of 4 feature maps at stages 1-4
        """
        f0 = self.initial_conv(x3)  # (B, 64, 256, 256)
        f1 = self.down1(f0)         # (B, 64, 128, 128)
        f2 = self.down2(f1)         # (B, 128, 64, 64)
        f3 = self.down3(f2)         # (B, 256, 32, 32)
        f4 = self.down4(f3)         # (B, 512, 16, 16)
        return [f1, f2, f3, f4]
