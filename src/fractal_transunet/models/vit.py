"""Transformer bottleneck over feature-map tokens (Dosovitskiy et al., 2020; Chen et al., 2021)."""

import math

import torch
from torch import Tensor, nn


def sinusoidal_positions(height: int, width: int, dim: int, device: torch.device) -> Tensor:
    """Fixed 2-D sine-cosine position embedding, shape `(height * width, dim)`.

    Half the channels encode the row and half the column. A fixed embedding
    works at any token grid, so the model runs on patches and on larger tiles
    without interpolating learned positions. `dim` must be divisible by 4.
    """
    quarter = dim // 4
    frequencies = torch.exp(
        -math.log(10_000.0) * torch.arange(quarter, device=device, dtype=torch.float32) / quarter
    )
    rows = torch.arange(height, device=device, dtype=torch.float32)[:, None] * frequencies
    cols = torch.arange(width, device=device, dtype=torch.float32)[:, None] * frequencies
    row_embedding = torch.cat([rows.sin(), rows.cos()], dim=1)
    col_embedding = torch.cat([cols.sin(), cols.cos()], dim=1)
    grid = torch.cat(
        [
            row_embedding[:, None, :].expand(height, width, 2 * quarter),
            col_embedding[None, :, :].expand(height, width, 2 * quarter),
        ],
        dim=2,
    )
    return grid.reshape(height * width, dim)


class TransformerLayer(nn.Module):
    """Pre-norm transformer encoder layer: LN, multi-head self-attention, LN, GELU MLP.

    Input and output `(B, N, dim)`.
    """

    def __init__(self, dim: int, heads: int, mlp_ratio: int) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim)
        )

    def forward(self, tokens: Tensor) -> Tensor:
        normed = self.attention_norm(tokens)
        attended, _ = self.attention(normed, normed, normed, need_weights=False)
        tokens = tokens + attended
        out: Tensor = tokens + self.mlp(self.mlp_norm(tokens))
        return out


class TransformerBottleneck(nn.Module):
    """1x1 projection to tokens, fixed positions, `layers` transformer layers, back to a map.

    Each pixel of the `(B, in_channels, h, w)` map is one token, as in
    TransUNet with patch size 1 on the CNN features. Output `(B, dim, h, w)`.

    Raises
    ------
    ValueError
        If `dim` is not divisible by 4 or by `heads`.
    """

    def __init__(self, in_channels: int, dim: int, layers: int, heads: int, mlp_ratio: int) -> None:
        super().__init__()
        if dim % 4 or dim % heads:
            raise ValueError(f"embedding dim {dim} must be divisible by 4 and by {heads} heads")
        self.project = nn.Conv2d(in_channels, dim, kernel_size=1)
        self.layers = nn.Sequential(
            *(TransformerLayer(dim, heads, mlp_ratio) for _ in range(layers))
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor) -> Tensor:
        features = self.project(x)
        batch, dim, height, width = features.shape
        tokens = features.flatten(2).transpose(1, 2)
        tokens = tokens + sinusoidal_positions(height, width, dim, tokens.device)
        tokens = self.norm(self.layers(tokens))
        out: Tensor = tokens.transpose(1, 2).reshape(batch, dim, height, width)
        return out
