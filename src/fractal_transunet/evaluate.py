"""Score every method per date against EMS, pool the test dates and bootstrap differences."""

import csv
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from fractal_transunet.config import EvaluateConfig, load_data_config
from fractal_transunet.data.attribution import write_attribution
from fractal_transunet.data.grid import HECTARES_PER_PIXEL
from fractal_transunet.data.manifest import DataManifest, load_manifest
from fractal_transunet.inference import load_prediction
from fractal_transunet.metrics import Counts, area_error_ha, confusion, f1, iou, tile_counts
from fractal_transunet.provenance import write_run_record
from fractal_transunet.runs import load_dates, paired_dates, split_of

LOGGER = logging.getLogger(__name__)
CONFIDENCE = 0.95


@dataclass(frozen=True)
class DateContext:
    """Facts about one date shared by every method."""

    date: str
    split: str
    gap_days: float
    valid_fraction: float
    ems_full_ha: float


@dataclass(frozen=True)
class DateScore:
    """One method on one date. Areas are hectares over valid pixels."""

    method: str
    date: str
    split: str
    gap_days: float
    valid_fraction: float
    iou: float
    f1: float
    predicted_ha: float
    ems_ha: float
    area_error_ha: float
    ems_full_ha: float


@dataclass(frozen=True)
class BootstrapResult:
    """Paired bootstrap of pooled test IoU difference `a - b`, tiles resampled within dates."""

    a: str
    b: str
    observed: float
    low: float
    high: float
    resamples: int


def _score(method: str, counts: Counts, context: DateContext) -> DateScore:
    return DateScore(
        method=method,
        date=context.date,
        split=context.split,
        gap_days=context.gap_days,
        valid_fraction=context.valid_fraction,
        ems_full_ha=context.ems_full_ha,
        iou=round(iou(counts), 4),
        f1=round(f1(counts), 4),
        predicted_ha=round((counts.tp + counts.fp) * HECTARES_PER_PIXEL, 2),
        ems_ha=round((counts.tp + counts.fn) * HECTARES_PER_PIXEL, 2),
        area_error_ha=round(area_error_ha(counts), 2),
    )


def pooled_iou_from_tiles(tiles: NDArray[np.int64]) -> float:
    """IoU of summed `(tp, fp, fn)` tile counts."""
    tp, fp, fn = (int(v) for v in tiles.sum(axis=0))
    return iou(Counts(tp, fp, fn))


def paired_bootstrap(
    tiles_a: Sequence[NDArray[np.int64]],
    tiles_b: Sequence[NDArray[np.int64]],
    resamples: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Observed difference and percentile 95 % interval of pooled IoU `a - b`.

    `tiles_a[d]` and `tiles_b[d]` are `(n_tiles, 3)` counts of date `d` on the
    same tiles. Each resample draws tiles with replacement within each date,
    the same draw for both methods. Neighbouring tiles are spatially
    correlated, so the interval is narrower than an independent-sample
    interval would be; read it as descriptive.
    """
    observed = pooled_iou_from_tiles(np.concatenate(tiles_a)) - pooled_iou_from_tiles(
        np.concatenate(tiles_b)
    )
    differences = np.empty(resamples)
    for r in range(resamples):
        draws = [rng.integers(len(t), size=len(t)) for t in tiles_a]
        a = np.concatenate([t[d] for t, d in zip(tiles_a, draws, strict=True)])
        b = np.concatenate([t[d] for t, d in zip(tiles_b, draws, strict=True)])
        differences[r] = pooled_iou_from_tiles(a) - pooled_iou_from_tiles(b)
    tail = (1 - CONFIDENCE) / 2
    low, high = np.quantile(differences, [tail, 1 - tail])
    return observed, float(low), float(high)


def _gap(manifest: DataManifest, date: str) -> float:
    return next(pair.gap_days for pair in manifest.pairs if pair.date == date)


def _write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summary_rows(
    scores: Sequence[DateScore], pooled: dict[str, Counts]
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for method, counts in pooled.items():
        test = [s for s in scores if s.method == method and s.split == "test"]
        rows.append(
            {
                "method": method,
                "test_dates": len(test),
                "pooled_iou": round(iou(counts), 4),
                "pooled_f1": round(f1(counts), 4),
                "mean_date_iou": round(float(np.mean([s.iou for s in test])), 4),
                "mean_date_f1": round(float(np.mean([s.f1 for s in test])), 4),
                "mean_area_error_ha": round(float(np.mean([s.area_error_ha for s in test])), 2),
                "mean_abs_area_error_ha": round(
                    float(np.mean([abs(s.area_error_ha) for s in test])), 2
                ),
            }
        )
    return rows


def evaluate(config: EvaluateConfig) -> list[dict[str, object]]:
    """Write `per_date.csv`, `summary.csv` and `bootstrap.json`; return the summary rows."""
    write_run_record(config, config.output_dir, config.seed)
    write_attribution(
        load_manifest(load_data_config(config.data_config).manifest_path), config.output_dir
    )
    scores, pooled, tiles = score_methods(config.data_config, config.methods)
    rng = np.random.default_rng(config.seed)
    comparisons = [
        BootstrapResult(
            a,
            b,
            *paired_bootstrap(tiles[a], tiles[b], config.bootstrap_resamples, rng),
            config.bootstrap_resamples,
        )
        for a, b in config.comparisons
    ]
    summary = _summary_rows(scores, pooled)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(config.output_dir / "per_date.csv", [asdict(s) for s in scores])
    _write_csv(config.output_dir / "summary.csv", summary)
    (config.output_dir / "bootstrap.json").write_text(
        json.dumps([asdict(c) for c in comparisons], indent=2) + "\n"
    )
    for row in summary:
        LOGGER.info("%s", row)
    return summary


TileCounts = dict[str, list[NDArray[np.int64]]]


def score_methods(
    data_config: Path, methods: Mapping[str, Path]
) -> tuple[list[DateScore], dict[str, Counts], TileCounts]:
    """Score each method's `predictions/<date>.npz` on every paired date.

    Returns per-date scores, pooled test-date counts per method, and per
    method one `(n_tiles, 3)` array of tile counts for each test date, oldest
    first.
    """
    data = load_data_config(data_config)
    manifest = load_manifest(data.manifest_path)
    scenes = load_dates(data, paired_dates(manifest))
    scores: list[DateScore] = []
    pooled = {method: Counts(0, 0, 0) for method in methods}
    tiles: dict[str, list[NDArray[np.int64]]] = {method: [] for method in methods}
    for scene in scenes:
        reference, valid = scene.label > 0, scene.valid
        split = split_of(manifest, scene.date)
        context = DateContext(
            date=scene.date,
            split=split,
            gap_days=_gap(manifest, scene.date),
            valid_fraction=round(float(valid.mean()), 4),
            ems_full_ha=round(float(reference.sum()) * HECTARES_PER_PIXEL, 2),
        )
        for method, directory in methods.items():
            predicted = load_prediction(directory / "predictions", scene.date)
            counts = confusion(predicted, reference, valid)
            scores.append(_score(method, counts, context))
            if split == "test":
                pooled[method] = pooled[method] + counts
                tiles[method].append(tile_counts(predicted, reference, valid, data.patch_size))
    return scores, pooled, tiles
