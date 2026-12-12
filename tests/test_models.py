import numpy as np
import pytest
import torch
from torch import nn

from fractal_transunet.config import ModelConfig
from fractal_transunet.losses import masked_dice_bce
from fractal_transunet.metrics import confusion, iou
from fractal_transunet.models.fractal import FractalBlock
from fractal_transunet.models.registry import MODEL_BUILDERS, build_model, parameter_count
from fractal_transunet.models.vit import TransformerBottleneck
from fractal_transunet.patches import PatchDataset, PreparedScene
from fractal_transunet.synthetic import synthetic_scene

BANDS = 6
HEADLINE_WIDTHS = {"unet": 22, "transunet": 21, "fractal": 18}
HEADLINE_PARAMETERS = {"unet": 912_253, "transunet": 919_549, "fractal": 921_637}
MATCH_TOLERANCE = 0.05


def small(name):
    return build_model(ModelConfig(name=name, base_width=4, fractal_depth=2), BANDS)


@pytest.mark.parametrize("name", sorted(MODEL_BUILDERS))
@pytest.mark.parametrize("size", [(16, 16), (32, 48), (37, 23), (64, 64)])
def test_output_is_one_logit_map_of_input_size(name, size):
    model = small(name).eval()
    with torch.no_grad():
        out = model(torch.randn(2, BANDS, *size))
    assert out.shape == (2, 1, *size)


@pytest.mark.parametrize("name", sorted(MODEL_BUILDERS))
def test_gradient_reaches_every_parameter(name):
    torch.manual_seed(0)
    model = small(name).train()
    model(torch.randn(2, BANDS, 32, 32)).mean().backward()
    if name == "fractal":
        for block in model.encoder:
            block.global_rate, block.local_rate = 0.0, 0.0
        model.zero_grad()
        model(torch.randn(2, BANDS, 32, 32)).mean().backward()
    missing = [
        n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0
    ]
    assert missing == []


def test_headline_models_match_parameters_within_five_percent():
    counts = {
        name: parameter_count(build_model(ModelConfig(name=name, base_width=w), BANDS))
        for name, w in HEADLINE_WIDTHS.items()
    }
    assert counts == HEADLINE_PARAMETERS
    assert max(counts.values()) / min(counts.values()) - 1 < MATCH_TOLERANCE


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_fractal_block_has_two_to_the_depth_minus_one_convolutions(depth):
    block = FractalBlock(3, 4, depth)
    assert block.convolution_count == 2**depth - 1
    assert sum(isinstance(m, nn.Conv2d) for m in block.modules()) == 2**depth - 1
    assert block(torch.randn(1, 3, 8, 8)).shape == (1, 4, 8, 8)


def test_drop_path_is_inactive_in_eval_mode():
    torch.manual_seed(0)
    block = FractalBlock(3, 4, 3, drop_rates=(0.9, 0.9)).eval()
    x = torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        first, second = block(x), block(x)
    assert torch.equal(first, second)


def test_drop_path_changes_training_outputs():
    torch.manual_seed(0)
    block = FractalBlock(3, 4, 3, drop_rates=(0.5, 0.5)).train()
    for module in block.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
    x = torch.randn(2, 3, 8, 8)
    outputs = [block(x) for _ in range(8)]
    assert any(not torch.allclose(outputs[0], other) for other in outputs[1:])


def test_fractal_depth_must_be_positive():
    with pytest.raises(ValueError, match="at least 1"):
        FractalBlock(3, 4, 0)


def test_transformer_rejects_dim_not_divisible_by_four():
    with pytest.raises(ValueError, match="divisible"):
        TransformerBottleneck(8, 18, 1, 2, 2)


@pytest.mark.parametrize("name", sorted(MODEL_BUILDERS))
def test_overfits_two_synthetic_patches(name):
    torch.manual_seed(0)
    scene = synthetic_scene(32, 3, "2021-10-01", np.random.default_rng(0))
    image = (scene.bands.astype("float32") / 10000.0 - 0.15) / 0.1
    prepared = PreparedScene("d", image, scene.label, np.ones_like(scene.label))
    data = PatchDataset([prepared], 16, 0.0, augment_seed=None)
    batch = [torch.stack(t) for t in zip(*(data[i] for i in (0, 3)), strict=True)]
    model = small(name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(80):
        optimizer.zero_grad()
        masked_dice_bce(model(batch[0]), batch[1], batch[2]).backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        predicted = (model(batch[0]) > 0).numpy()
    counts = confusion(predicted, batch[1].numpy() > 0, batch[2].numpy() > 0)
    assert iou(counts) > 0.9
