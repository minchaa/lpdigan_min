import torch
import torch.nn as nn
from .ebp_module import EBPModule
from .lpse_module import LPSEModule
from .encoder import Encoder
from .decoder import Decoder


class Generator(nn.Module):
    """LPDi GAN Generator.

    Orchestrates EBP Module, LPSE Module, Encoder, and Decoder to produce
    synthetic LP images from LP template, non-LP background, and LP style inputs.
    """

    def __init__(self, ngf=64):
        super().__init__()
        self.ebp = EBPModule(ngf)
        self.lpse = LPSEModule(ngf)
        self.encoder = Encoder(ngf)
        self.decoder = Decoder(ngf)

    def forward(self, x1, x2, x3):
        """
        Args:
            x1: LP template (B, 3, 256, 256)
            x2: Non-LP background (B, 3, 256, 256)
            x3: LP style (B, 3, 256, 256)
        Returns:
            Synthetic LP image (B, 3, 256, 256) in range [-1, 1]
        """
        ebp_features = self.ebp(x2)
        lpse_features = self.lpse(x3)
        bottleneck, skips = self.encoder(x1, ebp_features, lpse_features)
        output = self.decoder(bottleneck, skips)
        return output
