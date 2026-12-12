"""FractalNet block with join by mean and local and global drop-path (Larsson et al., 2016)."""

import torch
from torch import Tensor, nn

from fractal_transunet.models.layers import conv_bn_relu


class FractalBlock(nn.Module):
    """Fractal expansion `f_1 = conv`, `f_{C+1} = join(f_C o f_C, conv)` with C = `depth` columns.

    The block is laid out by columns as in the paper: column `c` (0-based) is a
    chain of `2**c` convolutions, so the block holds `2**depth - 1`
    convolutions and its longest path is `2**(depth - 1)` layers. After layer
    `i` of the deepest column, every column whose chain ends at `i` is joined by
    an element-wise mean and the result feeds all of them.

    Drop-path applies in training only. With probability `global_rate` a batch
    keeps a single random column end to end (global); otherwise each join
    drops each input with probability `local_rate`, always keeping at least
    one (local). In eval mode every join is a plain mean.

    Input `(B, in_channels, H, W)`, output `(B, out_channels, H, W)`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        depth: int,
        drop_rates: tuple[float, float] = (0.15, 0.5),
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError(f"fractal depth must be at least 1, got {depth}")
        self.depth = depth
        self.local_rate, self.global_rate = drop_rates
        self.columns = nn.ModuleList(
            nn.ModuleList(
                conv_bn_relu(in_channels if layer == 0 else out_channels, out_channels)
                for layer in range(2**column)
            )
            for column in range(depth)
        )

    @property
    def convolution_count(self) -> int:
        return sum(isinstance(module, nn.Conv2d) for module in self.modules())

    def _stride(self, column: int) -> int:
        return 1 << (self.depth - 1 - column)

    def _join(self, outputs: list[Tensor], active: list[int], kept_column: int | None) -> Tensor:
        if not self.training:
            return torch.stack(outputs).mean(dim=0)
        if kept_column is not None and kept_column in active:
            return outputs[active.index(kept_column)]
        keep = torch.rand(len(outputs)) >= self.local_rate
        if not bool(keep.any()):
            keep[torch.randint(len(outputs), (1,))] = True
        kept = [output for output, flag in zip(outputs, keep.tolist(), strict=True) if flag]
        return torch.stack(kept).mean(dim=0)

    def _global_column(self) -> int | None:
        if not self.training or float(torch.rand(())) >= self.global_rate:
            return None
        return int(torch.randint(self.depth, ()))

    def forward(self, x: Tensor) -> Tensor:
        kept_column = self._global_column()
        states = [x] * self.depth
        for step in range(1, 2 ** (self.depth - 1) + 1):
            active = [c for c in range(self.depth) if step % self._stride(c) == 0]
            outputs = [
                self.columns[c][step // self._stride(c) - 1](states[c])  # type: ignore[index]
                for c in active
            ]
            joined = self._join(outputs, active, kept_column)
            for c in active:
                states[c] = joined
        return states[-1]
