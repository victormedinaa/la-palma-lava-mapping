"""Three-level encoder-decoder; the models differ only in encoder stage and bottleneck."""

from collections.abc import Callable

from torch import Tensor, nn

from fractal_transunet.models.layers import UpStage, pad_to_multiple

DOWNSAMPLE_FACTOR = 8
StageFactory = Callable[[int, int], nn.Module]


class Segmenter(nn.Module):
    """U-shaped network with widths `w, 2w, 4w` in the encoder and `8w` at the bottleneck.

    `stage(in, out)` builds each encoder stage; `bottleneck` maps `4w` channels
    at 1/8 resolution to `8w`. The decoder is the same for every model:
    transposed convolution, skip concatenation and two convolutions per
    level, then a 1x1 head to one logit. Inputs of any size are
    replicate-padded to a multiple of 8 and the logits cropped back.

    Input `(B, in_channels, H, W)`, output logits `(B, 1, H, W)`.
    """

    def __init__(
        self, in_channels: int, width: int, stage: StageFactory, bottleneck: nn.Module
    ) -> None:
        super().__init__()
        self.encoder = nn.ModuleList(
            [stage(in_channels, width), stage(width, 2 * width), stage(2 * width, 4 * width)]
        )
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = bottleneck
        self.decoder = nn.ModuleList(
            [
                UpStage(8 * width, 4 * width),
                UpStage(4 * width, 2 * width),
                UpStage(2 * width, width),
            ]
        )
        self.head = nn.Conv2d(width, 1, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        height, width = x.shape[-2:]
        features = pad_to_multiple(x, DOWNSAMPLE_FACTOR)
        skips: list[Tensor] = []
        for index, stage in enumerate(self.encoder):
            features = stage(features if index == 0 else self.pool(features))
            skips.append(features)
        features = self.bottleneck(self.pool(features))
        for up, skip in zip(self.decoder, reversed(skips), strict=True):
            features = up(features, skip)
        logits: Tensor = self.head(features)
        return logits[..., :height, :width]
