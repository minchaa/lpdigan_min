import torch
import torch.nn as nn
from .blocks import DownBlock, FusionBlock


class Encoder(nn.Module):
    """4-stage encoder with EBP/LPSE feature fusion at each stage.

    Processes LP template x1 and fuses with features from EBP and LPSE modules
    at each downsampling stage. Stores skip connections for the decoder.
    """

    def __init__(self, ngf=64):
        super().__init__()
        self.initial_conv = nn.Sequential(
            nn.Conv2d(3, ngf, 7, stride=1, padding=3),
            nn.BatchNorm2d(ngf),
            nn.ReLU(inplace=True),
        )

        # 4 downsampling stages
        self.down1 = DownBlock(ngf, ngf)          # 64->64,  256->128
        self.down2 = DownBlock(ngf, ngf * 2)      # 64->128, 128->64
        self.down3 = DownBlock(ngf * 2, ngf * 4)  # 128->256, 64->32
        self.down4 = DownBlock(ngf * 4, ngf * 8)  # 256->512, 32->16

        # Fusion blocks at each stage
        self.fuse1 = FusionBlock(ngf, ngf)          # 64 -> 64
        self.fuse2 = FusionBlock(ngf * 2, ngf * 2)  # 128 -> 128
        self.fuse3 = FusionBlock(ngf * 4, ngf * 4)  # 256 -> 256
        self.fuse4 = FusionBlock(ngf * 8, ngf * 8)  # 512 -> 512

    def forward(self, x1, ebp_features, lpse_features):
        """
        Args:
            x1: LP template (B, 3, 256, 256)
            ebp_features: list of 4 features from EBP module
            lpse_features: list of 4 features from LPSE module
        Returns:
            bottleneck: (B, 512, 16, 16)
            skips: list of features for decoder skip connections
        """
        f0 = self.initial_conv(x1)  # (B, 64, 256, 256)
        skips = [f0]

        down_blocks = [self.down1, self.down2, self.down3, self.down4]
        fuse_blocks = [self.fuse1, self.fuse2, self.fuse3, self.fuse4]

        f = f0
        for i in range(4):
            f = down_blocks[i](f)
            f = fuse_blocks[i](f, ebp_features[i], lpse_features[i])
            skips.append(f)

        return f, skips  # bottleneck = skips[-1] = (B, 512, 16, 16)
