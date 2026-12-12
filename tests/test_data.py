import pytest
import torch

from fractal_transunet.config import load_config
from fractal_transunet.shapes import SyntheticShapes


def test_samples_are_deterministic_and_binary():
    a = SyntheticShapes(4, 32, seed=1)[2]
    b = SyntheticShapes(4, 32, seed=1)[2]
    assert torch.equal(a[0], b[0])
    assert torch.equal(a[1], b[1])
    assert set(a[1].unique().tolist()) <= {0.0, 1.0}
    assert a[0].shape == (3, 32, 32)
    assert a[1].shape == (1, 32, 32)


def test_different_seeds_differ():
    assert not torch.equal(
        SyntheticShapes(1, 32, seed=1)[0][0], SyntheticShapes(1, 32, seed=2)[0][0]
    )


def test_index_out_of_range_raises():
    with pytest.raises(IndexError):
        SyntheticShapes(2, 16, seed=0)[2]


def test_missing_config_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="config file not found"):
        load_config(tmp_path / "absent.yaml")
