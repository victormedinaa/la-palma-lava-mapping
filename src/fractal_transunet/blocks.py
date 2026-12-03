"""Building blocks shared by the segmentation models."""

import torch
from torch import Tensor, nn


class ResidualBlock(nn.Module):
    """Pre-activation residual block with two 3x3 convolutions.

    A 1x1 projection shortcut is used when the channel count changes, so the
    block is `F(x) + x` only when `in_channels == out_channels`.

    Input `(B, in_channels, H, W)`, output `(B, out_channels, H, W)`.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        )
        self.shortcut: nn.Module = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.body(x) + self.shortcut(x)
        return out


class AttentionGate(nn.Module):
    """Additive attention gate on a skip connection (Oktay et al., 2018).

    `gate` is the decoder feature `(B, gate_channels, H, W)` and `skip` the
    encoder feature `(B, skip_channels, H, W)` at the same resolution. The
    output is `skip` scaled by a per-pixel coefficient in `(0, 1)`.
    """

    def __init__(self, gate_channels: int, skip_channels: int, inner_channels: int) -> None:
        super().__init__()
        self.project_gate = nn.Sequential(
            nn.Conv2d(gate_channels, inner_channels, kernel_size=1),
            nn.BatchNorm2d(inner_channels),
        )
        self.project_skip = nn.Sequential(
            nn.Conv2d(skip_channels, inner_channels, kernel_size=1),
            nn.BatchNorm2d(inner_channels),
        )
        self.coefficient = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(inner_channels, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, gate: Tensor, skip: Tensor) -> Tensor:
        joint = self.project_gate(gate) + self.project_skip(skip)
        gated: Tensor = skip * self.coefficient(joint)
        return gated


class SelfAttention2d(nn.Module):
    """Global multi-head self-attention over the pixels of a feature map.

    Computes `softmax(Q K^T / sqrt(d_head)) V` with a residual connection and
    instance normalisation on the input. There is no feed-forward layer and no
    positional encoding; the M2 transformer bottleneck replaces this block.

    Input and output `(B, channels, H, W)`; `channels` must be divisible by
    `num_heads`.
    """

    def __init__(self, channels: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels {channels} not divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.norm = nn.InstanceNorm2d(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        head_dim = channels // self.num_heads
        qkv = self.qkv(self.norm(x)).reshape(batch, 3, self.num_heads, head_dim, height * width)
        query, key, value = (qkv[:, i].transpose(2, 3) for i in range(3))
        weights = (query @ key.transpose(-2, -1)) * head_dim**-0.5
        weights = self.dropout(weights.softmax(dim=-1))
        attended = (weights @ value).transpose(2, 3).reshape(batch, channels, height, width)
        out: Tensor = x + self.proj(attended)
        return out


def pad_to_multiple(x: Tensor, multiple: int) -> tuple[Tensor, tuple[int, int]]:
    """Replicate-pad the bottom and right edges so H and W are multiples of `multiple`.

    Returns the padded tensor and the original `(H, W)` for cropping.
    """
    height, width = x.shape[-2:]
    pad_h = (-height) % multiple
    pad_w = (-width) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, (height, width)
    padded = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    return padded, (height, width)
