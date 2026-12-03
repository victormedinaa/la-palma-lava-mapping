"""Attention residual U-Net with a self-attention bottleneck."""

import torch
from torch import Tensor, nn

from fractal_transunet.blocks import (
    AttentionGate,
    ResidualBlock,
    SelfAttention2d,
    pad_to_multiple,
)

DOWNSAMPLE_FACTOR = 8
ATTENTION_HEADS = 8


class AttentionResUNet(nn.Module):
    """Three-level residual U-Net with attention-gated skips and a self-attention bottleneck.

    This is the architecture the repository started from. It contains no
    fractal block; the fractal encoder arrives with the M2 model zoo. Inputs of
    any spatial size are replicate-padded to a multiple of 8 and the logits are
    cropped back, so the output is `(B, out_channels, H, W)` for input
    `(B, in_channels, H, W)`. The output is raw logits.

    Parameters
    ----------
    in_channels
        Number of input channels.
    out_channels
        Number of output logit channels.
    base_filters
        Channels of the first level; deeper levels use 2x, 4x and 8x.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_filters: int = 32) -> None:
        super().__init__()
        f = base_filters
        self.enc1 = ResidualBlock(in_channels, f)
        self.enc2 = ResidualBlock(f, f * 2)
        self.enc3 = ResidualBlock(f * 2, f * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ResidualBlock(f * 4, f * 8)
        self.attention = SelfAttention2d(f * 8, num_heads=ATTENTION_HEADS)
        self.up3 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
        self.gate3 = AttentionGate(f * 4, f * 4, f)
        self.dec3 = ResidualBlock(f * 8, f * 4)
        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.gate2 = AttentionGate(f * 2, f * 2, f)
        self.dec2 = ResidualBlock(f * 4, f * 2)
        self.up1 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.gate1 = AttentionGate(f, f, f // 2)
        self.dec1 = ResidualBlock(f * 2, f)
        self.head = nn.Conv2d(f, out_channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        x, (height, width) = pad_to_multiple(x, DOWNSAMPLE_FACTOR)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.attention(self.bottleneck(self.pool(e3)))
        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, self.gate3(d3, e3)], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, self.gate2(d2, e2)], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, self.gate1(d1, e1)], dim=1))
        logits: Tensor = self.head(d1)
        return logits[..., :height, :width]
