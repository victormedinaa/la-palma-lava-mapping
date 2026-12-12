"""Training loop and command-line entry point."""

import argparse
import logging
import random
from collections.abc import Sequence, Sized
from pathlib import Path
from typing import cast

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from fractal_transunet.config import RunConfig, load_config
from fractal_transunet.losses import dice_bce_loss, soft_dice
from fractal_transunet.manifest import write_manifest
from fractal_transunet.model import AttentionResUNet
from fractal_transunet.shapes import SyntheticShapes

LOGGER = logging.getLogger("fractal_transunet")


def seed_everything(seed: int) -> None:
    """Seed `random` and PyTorch. Data generation uses its own seeded NumPy generators."""
    random.seed(seed)
    torch.manual_seed(seed)


def train_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[Tensor, Tensor]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Run one epoch and return the mean training loss."""
    model.train()
    total = 0.0
    for images, masks in loader:
        optimizer.zero_grad()
        loss = dice_bce_loss(model(images.to(device)), masks.to(device))
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        total += loss.item() * images.shape[0]
    return total / len(cast(Sized, loader.dataset))


@torch.no_grad()
def validation_dice(
    model: nn.Module, loader: DataLoader[tuple[Tensor, Tensor]], device: torch.device
) -> float:
    """Return the mean per-image soft Dice over the loader."""
    model.eval()
    scores: list[Tensor] = []
    for images, masks in loader:
        scores.append(soft_dice(model(images.to(device)), masks.to(device)))
    return torch.cat(scores).mean().item()


def run(config: RunConfig) -> float:
    """Train on synthetic shapes, write outputs, and return the final validation Dice."""
    seed_everything(config.seed)
    write_manifest(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = SyntheticShapes(config.train_images, config.image_size, seed=config.seed)
    val_set = SyntheticShapes(config.val_images, config.image_size, seed=config.seed + 1)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_set, batch_size=config.batch_size, shuffle=True, generator=generator
    )
    val_loader = DataLoader(val_set, batch_size=config.batch_size)
    model = AttentionResUNet(base_filters=config.base_filters).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    dice = 0.0
    for epoch in range(1, config.epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, device)
        dice = validation_dice(model, val_loader, device)
        LOGGER.info("epoch %d loss %.4f val_dice %.4f", epoch, loss, dice)
    torch.save(model.state_dict(), config.output_dir / "last.pt")
    return dice


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point: `fractal-train --config PATH`."""
    parser = argparse.ArgumentParser(
        prog="fractal-train", description="Train on the synthetic shapes dataset."
    )
    parser.add_argument("--config", type=Path, required=True, help="YAML run configuration.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(load_config(args.config))
