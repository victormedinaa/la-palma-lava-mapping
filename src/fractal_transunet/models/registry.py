"""Composition root for the model zoo: config name to network."""

from collections.abc import Callable

from torch import nn

from fractal_transunet.config import ModelConfig, ModelName
from fractal_transunet.models.fractal import FractalBlock
from fractal_transunet.models.layers import DoubleConv
from fractal_transunet.models.segmenter import Segmenter
from fractal_transunet.models.vit import TransformerBottleneck


def _transformer(config: ModelConfig) -> nn.Module:
    width = config.base_width
    return TransformerBottleneck(
        4 * width, 8 * width, config.vit_layers, config.vit_heads, config.mlp_ratio
    )


def build_unet(config: ModelConfig, in_channels: int) -> nn.Module:
    """Plain U-Net: double-convolution stages and a double-convolution bottleneck."""
    width = config.base_width
    return Segmenter(in_channels, width, DoubleConv, DoubleConv(4 * width, 8 * width))


def build_transunet(config: ModelConfig, in_channels: int) -> nn.Module:
    """TransUNet-style: U-Net encoder stages and a transformer bottleneck."""
    return Segmenter(in_channels, config.base_width, DoubleConv, _transformer(config))


def build_fractal(config: ModelConfig, in_channels: int) -> nn.Module:
    """FractalTransUNet: fractal encoder stages and the same transformer bottleneck."""
    rates = (config.drop_path_local, config.drop_path_global)

    def stage(stage_in: int, stage_out: int) -> nn.Module:
        return FractalBlock(stage_in, stage_out, config.fractal_depth, rates)

    return Segmenter(in_channels, config.base_width, stage, _transformer(config))


MODEL_BUILDERS: dict[ModelName, Callable[[ModelConfig, int], nn.Module]] = {
    "unet": build_unet,
    "transunet": build_transunet,
    "fractal": build_fractal,
}


def build_model(config: ModelConfig, in_channels: int) -> nn.Module:
    """Construct the network named by `config.name`."""
    return MODEL_BUILDERS[config.name](config, in_channels)


def parameter_count(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
