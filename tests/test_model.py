import pytest
import torch

from fractal_transunet.model import AttentionResUNet


@pytest.fixture
def model() -> AttentionResUNet:
    return AttentionResUNet(base_filters=8)


@pytest.mark.parametrize("size", [(64, 64), (100, 100), (33, 47), (16, 16)])
def test_output_shape_matches_input_for_any_size(model: AttentionResUNet, size: tuple[int, int]):
    x = torch.randn(2, 3, *size)
    assert model(x).shape == (2, 1, *size)


def test_every_parameter_receives_gradient(model: AttentionResUNet):
    model(torch.randn(2, 3, 32, 32)).mean().backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing


def test_output_is_logits_not_probabilities(model: AttentionResUNet):
    model.eval()
    out = model(torch.randn(2, 3, 32, 32) * 10)
    assert out.min() < 0 or out.max() > 1
