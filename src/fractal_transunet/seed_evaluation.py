"""Score every run of every method on the test dates and summarise across seeds."""

import csv
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from fractal_transunet.config import SeedEvaluateConfig, load_data_config
from fractal_transunet.data.attribution import write_attribution
from fractal_transunet.data.manifest import load_manifest
from fractal_transunet.evaluate import score_methods
from fractal_transunet.provenance import write_run_record
from fractal_transunet.seed_statistics import (
    RunScore,
    SeedComparison,
    SeedSummary,
    compare_seeds,
    date_mean_scores,
    run_scores,
    summarise_seeds,
)

LOGGER = logging.getLogger(__name__)
METRIC_DIGITS = 4
AREA_DIGITS = 2


def _rounded(row: dict[str, object]) -> dict[str, object]:
    def fix(key: str, value: object) -> object:
        if not isinstance(value, float):
            return value
        return round(value, AREA_DIGITS if "area" in key else METRIC_DIGITS)

    return {key: fix(key, value) for key, value in row.items()}


def _write_csv(path: Path, rows: Sequence[RunScore | SeedSummary]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0])), lineterminator="\n")
        writer.writeheader()
        writer.writerows(_rounded(asdict(row)) for row in rows)


MethodRunTiles = dict[str, list[list[NDArray[np.int64]]]]


def score_runs(config: SeedEvaluateConfig) -> tuple[list[RunScore], MethodRunTiles]:
    """Per-run test scores, and per method one list of test-date tile counts per run."""
    directories = {str(path): path for paths in config.runs.values() for path in paths}
    dates, pooled, tiles = score_methods(config.data_config, directories)
    scores: list[RunScore] = []
    run_tiles: MethodRunTiles = {}
    for method, paths in config.runs.items():
        run_tiles[method] = [tiles[str(path)] for path in paths]
        for path in paths:
            test = [s for s in dates if s.method == str(path) and s.split == "test"]
            scores.extend(run_scores(method, path.name, test, pooled[str(path)]))
    return scores, run_tiles


def evaluate_seeds(config: SeedEvaluateConfig) -> list[SeedSummary]:
    """Write `per_run.csv`, `seed_summary.csv` and `seed_bootstrap.json`; return the summary."""
    write_run_record(config, config.output_dir, config.seed)
    write_attribution(
        load_manifest(load_data_config(config.data_config).manifest_path), config.output_dir
    )
    scores, run_tiles = score_runs(config)
    summary = summarise_seeds([*scores, *date_mean_scores(scores)])
    rng = np.random.default_rng(config.seed)
    comparisons: list[SeedComparison] = [
        compare_seeds((a, b), run_tiles[a], run_tiles[b], config.bootstrap_resamples, rng)
        for a, b in config.comparisons
    ]
    _write_csv(config.output_dir / "per_run.csv", scores)
    _write_csv(config.output_dir / "seed_summary.csv", summary)
    (config.output_dir / "seed_bootstrap.json").write_text(
        json.dumps([_rounded(asdict(c)) for c in comparisons], indent=2) + "\n"
    )
    for comparison in comparisons:
        LOGGER.info("%s", comparison)
    return summary
