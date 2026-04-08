import torch
import torch.nn as nn
from .blocks import UpBlock, ResBlock


class Decoder(nn.Module):
    """Decoder with ResBlocks and skip connections.

    Takes bottleneck features and skip connections from the encoder,
    progressively upsamples to generate the final synthetic LP image.
    """

    def __init__(self, ngf=64):
        super().__init__()

        # Bottleneck ResBlock
        self.bottleneck_res = ResBlock(ngf * 8)  # 512

        # Stage 4->3: 512 -> 256, 16->32
        self.up4 = UpBlock(ngf * 8, ngf * 4)
        self.reduce4 = nn.Sequential(
            nn.Conv2d(ngf * 4 + ngf * 4, ngf * 4, 1),  # cat(256+256) -> 256
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(inplace=True),
        )
        self.res4 = ResBlock(ngf * 4)

        # Stage 3->2: 256 -> 128, 32->64
        self.up3 = UpBlock(ngf * 4, ngf * 2)
        self.reduce3 = nn.Sequential(
            nn.Conv2d(ngf * 2 + ngf * 2, ngf * 2, 1),  # cat(128+128) -> 128
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(inplace=True),
        )
        self.res3 = ResBlock(ngf * 2)

        # Stage 2->1: 128 -> 64, 64->128
        self.up2 = UpBlock(ngf * 2, ngf)
        self.reduce2 = nn.Sequential(
            nn.Conv2d(ngf + ngf, ngf, 1),  # cat(64+64) -> 64
            nn.BatchNorm2d(ngf),
            nn.ReLU(inplace=True),
        )
        self.res2 = ResBlock(ngf)

        # Stage 1->0: 64 -> 64, 128->256
        self.up1 = UpBlock(ngf, ngf)
        self.reduce1 = nn.Sequential(
            nn.Conv2d(ngf + ngf, ngf, 1),  # cat(64+64) -> 64
            nn.BatchNorm2d(ngf),
            nn.ReLU(inplace=True),
        )
        self.res1 = ResBlock(ngf)

        # Final output
        self.final = nn.Sequential(
            nn.Conv2d(ngf, 3, 7, stride=1, padding=3),
            nn.Tanh(),
        )

    def forward(self, bottleneck, skips):
        """
        Args:
            bottleneck: (B, 512, 16, 16)
            skips: [f0(64,256), f1(64,128), f2(128,64), f3(256,32), f4(512,16)]
        Returns:
            output: (B, 3, 256, 256)
        """
        x = self.bottleneck_res(bottleneck)                           # (B, 512, 16, 16)

        x = self.up4(x)                                               # (B, 256, 32, 32)
        x = self.reduce4(torch.cat([x, skips[3]], dim=1))             # cat with f3
        x = self.res4(x)                                              # (B, 256, 32, 32)

        x = self.up3(x)                                               # (B, 128, 64, 64)
        x = self.reduce3(torch.cat([x, skips[2]], dim=1))             # cat with f2
        x = self.res3(x)                                              # (B, 128, 64, 64)

        x = self.up2(x)                                               # (B, 64, 128, 128)
        x = self.reduce2(torch.cat([x, skips[1]], dim=1))             # cat with f1
        x = self.res2(x)                                              # (B, 64, 128, 128)

        x = self.up1(x)                                               # (B, 64, 256, 256)
        x = self.reduce1(torch.cat([x, skips[0]], dim=1))             # cat with f0
        x = self.res1(x)                                              # (B, 64, 256, 256)

        return self.final(x)                                           # (B, 3, 256, 256)
