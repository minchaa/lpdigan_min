import torch
import torch.nn as nn
from .blocks import DownBlock, UpBlock


class EBPModule(nn.Module):
    """Enhanced Background Perception Module.

    U-shaped structure that extracts background features with global context.
    Downsamples x2 through 4 stages, then upsamples deeper features and
    concatenates with shallower ones for better global perception.
    """

    def __init__(self, ngf=64):
        super().__init__()
        self.initial_conv = nn.Sequential(
            nn.Conv2d(3, ngf, 7, stride=1, padding=3),
            nn.BatchNorm2d(ngf),
            nn.ReLU(inplace=True),
        )

        # Downsampling path
        self.down1 = DownBlock(ngf, ngf)          # 64->64,  256->128
        self.down2 = DownBlock(ngf, ngf * 2)      # 64->128, 128->64
        self.down3 = DownBlock(ngf * 2, ngf * 4)  # 128->256, 64->32
        self.down4 = DownBlock(ngf * 4, ngf * 8)  # 256->512, 32->16

        # Upsampling path for global context enrichment
        # Up from Feature-4 to connect with Feature-3
        self.up4_3 = UpBlock(ngf * 8, ngf * 4)    # 512->256, 16->32
        self.reduce3 = nn.Sequential(
            nn.Conv2d(ngf * 4 + ngf * 4, ngf * 4, 1),  # cat(256+256)=512 -> 256
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(inplace=True),
        )

        # Up from enriched Feature-3 to connect with Feature-2
        self.up3_2 = UpBlock(ngf * 4, ngf * 2)    # 256->128, 32->64
        self.reduce2 = nn.Sequential(
            nn.Conv2d(ngf * 2 + ngf * 2, ngf * 2, 1),  # cat(128+128)=256 -> 128
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(inplace=True),
        )

        # Up from enriched Feature-2 to connect with Feature-1
        self.up2_1 = UpBlock(ngf * 2, ngf)        # 128->64, 64->128
        self.reduce1 = nn.Sequential(
            nn.Conv2d(ngf + ngf, ngf, 1),          # cat(64+64)=128 -> 64
            nn.BatchNorm2d(ngf),
            nn.ReLU(inplace=True),
        )

    def forward(self, x2):
        """
        Args:
            x2: Non-LP background input (B, 3, 256, 256)
        Returns:
            list of 4 feature maps [F1_EBP, F2_EBP, F3_EBP, F4_EBP]
        """
        f0 = self.initial_conv(x2)  # (B, 64, 256, 256)

        # Downsampling path
        feat1 = self.down1(f0)      # (B, 64, 128, 128)
        feat2 = self.down2(feat1)   # (B, 128, 64, 64)
        feat3 = self.down3(feat2)   # (B, 256, 32, 32)
        feat4 = self.down4(feat3)   # (B, 512, 16, 16)

        # Upsampling path: enrich shallower features with global context
        # F4_EBP is used directly
        f4_ebp = feat4              # (B, 512, 16, 16)

        # Enrich Feature-3 with upsampled Feature-4
        up4 = self.up4_3(feat4)     # (B, 256, 32, 32)
        f3_ebp = self.reduce3(torch.cat([feat3, up4], dim=1))  # (B, 256, 32, 32)

        # Enrich Feature-2 with upsampled enriched Feature-3
        up3 = self.up3_2(f3_ebp)    # (B, 128, 64, 64)
        f2_ebp = self.reduce2(torch.cat([feat2, up3], dim=1))  # (B, 128, 64, 64)

        # Enrich Feature-1 with upsampled enriched Feature-2
        up2 = self.up2_1(f2_ebp)    # (B, 64, 128, 128)
        f1_ebp = self.reduce1(torch.cat([feat1, up2], dim=1))  # (B, 64, 128, 128)

        return [f1_ebp, f2_ebp, f3_ebp, f4_ebp]
