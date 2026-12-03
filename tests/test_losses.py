import torch

from fractal_transunet.losses import dice_bce_loss, soft_dice

LARGE_LOGIT = 20.0


def test_soft_dice_perfect_and_disjoint():
    target = torch.zeros(2, 1, 4, 4)
    target[0, 0, :2] = 1
    target[1, 0, 2:] = 1
    logits = torch.where(target > 0, LARGE_LOGIT, -LARGE_LOGIT)
    assert torch.allclose(soft_dice(logits, target), torch.ones(2), atol=1e-3)
    assert torch.all(soft_dice(-logits, target) < 1e-3)


def test_soft_dice_hand_computed():
    target = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    logits = torch.where(torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]]) > 0, LARGE_LOGIT, -LARGE_LOGIT)
    expected = 2 * 1 / (1 + 2)
    assert torch.allclose(soft_dice(logits, target), torch.tensor([expected]), atol=1e-3)


def test_loss_is_finite_for_extreme_logits():
    target = torch.zeros(1, 1, 4, 4)
    logits = torch.full((1, 1, 4, 4), 1e4)
    assert torch.isfinite(dice_bce_loss(logits, target))
