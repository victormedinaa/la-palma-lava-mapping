"""One training loop for every model: masked Dice + BCE, AdamW, warmup, cosine, early stop."""

import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from fractal_transunet.config import DataConfig, ModelConfig, TrainConfig, load_data_config
from fractal_transunet.data.attribution import write_attribution
from fractal_transunet.data.manifest import DataManifest, load_manifest
from fractal_transunet.inference import DECISION_THRESHOLD, predict_probabilities, save_prediction
from fractal_transunet.losses import masked_dice_bce
from fractal_transunet.metrics import Counts, confusion, iou
from fractal_transunet.models.registry import build_model, parameter_count
from fractal_transunet.patches import BandStats, PatchDataset, PreparedScene, band_stats, prepare
from fractal_transunet.provenance import write_run_record
from fractal_transunet.runs import load_dates, paired_dates, seed_everything

LOGGER = logging.getLogger(__name__)
MIN_VALID_FRACTION = 0.25
INFERENCE_BATCH = 32
LAST_CHECKPOINT = "last.pt"
BEST_CHECKPOINT = "best.pt"


@dataclass
class TrainState:
    """Mutable bookkeeping saved in every checkpoint."""

    epoch: int = 0
    best_iou: float = -1.0
    best_epoch: int = 0
    stale_epochs: int = 0
    seconds: float = 0.0
    history: list[dict[str, float]] = field(default_factory=list)


@dataclass(frozen=True)
class TrainedModel:
    """A network with what inference needs: config, band order, statistics and patch size."""

    model: nn.Module
    model_config: ModelConfig
    bands: tuple[str, ...]
    stats: BandStats
    patch_size: int


def warmup_cosine_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    """Learning-rate multiplier: linear warmup to 1, then cosine decay to 0 at `total_steps`."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _train_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> float:
    model.train()
    device = next(model.parameters()).device
    total, batches = 0.0, 0
    for images, labels, valid in loader:
        optimizer.zero_grad()
        loss = masked_dice_bce(model(images.to(device)), labels.to(device), valid.to(device))
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        scheduler.step()
        total += loss.item()
        batches += 1
    return total / max(1, batches)


def pooled_iou(model: nn.Module, scenes: list[PreparedScene], patch_size: int) -> float:
    """IoU over all valid pixels of `scenes` at the 0.5 probability threshold."""
    counts = Counts(0, 0, 0)
    for scene in scenes:
        probabilities = predict_probabilities(model, scene.image, patch_size, INFERENCE_BATCH)
        counts = counts + confusion(
            probabilities >= DECISION_THRESHOLD, scene.label > 0, scene.valid > 0
        )
    return iou(counts)


def _checkpoint(
    trained: TrainedModel, state: TrainState, extra: dict[str, object]
) -> dict[str, object]:
    return {
        "model_state": trained.model.state_dict(),
        "model_config": trained.model_config.model_dump(),
        "bands": list(trained.bands),
        "stats": asdict(trained.stats),
        "patch_size": trained.patch_size,
        "state": asdict(state),
        **extra,
    }


def load_trained(path: Path) -> TrainedModel:
    """Rebuild a model from a checkpoint written by `train`.

    Raises
    ------
    FileNotFoundError
        If `path` does not exist.
    """
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}; train a model with `lava train`")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model_config = ModelConfig.model_validate(payload["model_config"])
    bands = tuple(payload["bands"])
    model = build_model(model_config, len(bands))
    model.load_state_dict(payload["model_state"])
    model.eval()
    stats = BandStats(tuple(payload["stats"]["mean"]), tuple(payload["stats"]["std"]))
    return TrainedModel(model, model_config, bands, stats, int(payload["patch_size"]))


def _loader(
    dataset: PatchDataset, config: TrainConfig
) -> DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    generator = torch.Generator().manual_seed(config.seed)
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=True, generator=generator)


def _limit(dataset: PatchDataset, config: TrainConfig) -> None:
    if config.max_train_patches is None or config.max_train_patches >= len(dataset.index):
        return
    order = np.random.default_rng(config.seed).permutation(len(dataset.index))
    dataset.index = [dataset.index[i] for i in sorted(order[: config.max_train_patches])]


def _write_predictions(
    trained: TrainedModel, data: DataConfig, manifest: DataManifest, directory: Path
) -> None:
    dates = paired_dates(manifest)
    for scene in load_dates(data, dates):
        prepared = prepare(scene, trained.stats)
        probabilities = predict_probabilities(
            trained.model, prepared.image, trained.patch_size, INFERENCE_BATCH
        )
        save_prediction(probabilities >= DECISION_THRESHOLD, directory, scene.date)


@dataclass
class Session:
    """Everything a training loop mutates."""

    config: TrainConfig
    data: DataConfig
    manifest: DataManifest
    trained: TrainedModel
    train_set: PatchDataset
    val_scenes: list[PreparedScene]
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LambdaLR
    state: TrainState


def _session(config: TrainConfig) -> Session:
    data = load_data_config(config.data_config)
    manifest = load_manifest(data.manifest_path)
    train_scenes = load_dates(data, manifest.split.train)
    stats = band_stats(train_scenes)
    train_set = PatchDataset(
        [prepare(s, stats) for s in train_scenes], data.patch_size, MIN_VALID_FRACTION, config.seed
    )
    _limit(train_set, config)
    model = build_model(config.model, len(manifest.bands))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    loader = _loader(train_set, config)
    total_steps = config.max_epochs * len(loader)
    warmup = max(1, int(config.warmup_fraction * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: warmup_cosine_factor(step, total_steps, warmup)
    )
    return Session(
        config=config,
        data=data,
        manifest=manifest,
        trained=TrainedModel(model, config.model, tuple(manifest.bands), stats, data.patch_size),
        train_set=train_set,
        val_scenes=[prepare(s, stats) for s in load_dates(data, manifest.split.val)],
        loader=loader,
        optimizer=optimizer,
        scheduler=scheduler,
        state=TrainState(),
    )


def _resume(session: Session, path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint to resume from not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    session.trained.model.load_state_dict(payload["model_state"])
    session.optimizer.load_state_dict(payload["optimizer_state"])
    session.scheduler.load_state_dict(payload["scheduler_state"])
    torch.set_rng_state(payload["torch_rng"])
    session.state = TrainState(**payload["state"])
    LOGGER.info("resumed from epoch %d", session.state.epoch)


def _run_epoch(session: Session) -> None:
    state, output_dir = session.state, session.config.output_dir
    started = time.perf_counter()
    session.train_set.set_epoch(state.epoch)
    loss = _train_epoch(session.trained.model, session.loader, session.optimizer, session.scheduler)
    val_iou = pooled_iou(session.trained.model, session.val_scenes, session.data.patch_size)
    state.epoch += 1
    state.seconds += time.perf_counter() - started
    state.history.append({"epoch": state.epoch, "loss": loss, "val_iou": val_iou})
    if val_iou > state.best_iou:
        state.best_iou, state.best_epoch, state.stale_epochs = val_iou, state.epoch, 0
        torch.save(_checkpoint(session.trained, state, {}), output_dir / BEST_CHECKPOINT)
    else:
        state.stale_epochs += 1
    extra = {
        "optimizer_state": session.optimizer.state_dict(),
        "scheduler_state": session.scheduler.state_dict(),
        "torch_rng": torch.get_rng_state(),
    }
    torch.save(_checkpoint(session.trained, state, extra), output_dir / LAST_CHECKPOINT)
    LOGGER.info("epoch %d loss %.4f val_iou %.4f", state.epoch, loss, val_iou)


def _summary(session: Session) -> dict[str, object]:
    state = session.state
    return {
        "model": session.config.model.name,
        "seed": session.config.seed,
        "parameters": parameter_count(session.trained.model),
        "best_epoch": state.best_epoch,
        "best_val_iou": state.best_iou,
        "epochs_run": state.epoch,
        "train_seconds": round(state.seconds, 1),
        "training_patches": len(session.train_set),
        "torch_threads": torch.get_num_threads(),
    }


def train(config: TrainConfig, resume_from: Path | None) -> TrainState:
    """Train, keep the best checkpoint by validation IoU, then predict every paired date.

    Writes `config.yaml`, `provenance.json`, `ATTRIBUTION.txt` (real data only),
    `last.pt`, `best.pt`,
    `summary.json` and `predictions/<date>.npz` into `config.output_dir`.
    With `resume_from`, training continues from that checkpoint.
    """
    seed_everything(config.seed)
    write_run_record(config, config.output_dir, config.seed)
    session = _session(config)
    write_attribution(session.manifest, config.output_dir)
    if resume_from is not None:
        _resume(session, resume_from)
    LOGGER.info(
        "%s: %d parameters, %d training patches, %d batches per epoch",
        config.model.name,
        parameter_count(session.trained.model),
        len(session.train_set),
        len(session.loader),
    )
    while session.state.epoch < config.max_epochs and session.state.stale_epochs < config.patience:
        _run_epoch(session)
    best = load_trained(config.output_dir / BEST_CHECKPOINT)
    _write_predictions(best, session.data, session.manifest, config.output_dir / "predictions")
    summary = _summary(session)
    (config.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return session.state
