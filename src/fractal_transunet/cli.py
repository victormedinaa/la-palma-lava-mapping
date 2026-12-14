"""Command-line interface: `lava <command> --config PATH`."""

import argparse
import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from fractal_transunet.baseline import run_baseline
from fractal_transunet.complexity import run_complexity
from fractal_transunet.config import (
    BaselineConfig,
    ComplexityConfig,
    DeployConfig,
    EvaluateConfig,
    SeedEvaluateConfig,
    load_data_config,
    load_train_config,
    read_config,
    with_seed,
)
from fractal_transunet.data.manifest import load_manifest
from fractal_transunet.data.pipeline import build_manifest, fetch, http_client
from fractal_transunet.deploy import run_deployment
from fractal_transunet.evaluate import evaluate
from fractal_transunet.figures import make_figures, make_seed_figures
from fractal_transunet.predict import predict_scene
from fractal_transunet.scl_census import planetary_computer_reader, run_census
from fractal_transunet.seed_evaluation import evaluate_seeds
from fractal_transunet.synthetic import write_synthetic_dataset
from fractal_transunet.train import train

LOGGER = logging.getLogger("fractal_transunet")
DEFAULT_DATA_CONFIG = Path("configs/data.yaml")
SYNTHETIC_SIZE = 128
SYNTHETIC_DATES = 6
DEFAULT_CENSUS_DATE = "2021-09-30"
DEFAULT_CENSUS_DIR = Path("results/scl_census")
Handler = Callable[[argparse.Namespace], None]


def non_negative_int(text: str) -> int:
    """Argparse type for seeds: an integer of at least 0."""
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"expected an integer >= 0, got {value}")
    return value


def _data_manifest(args: argparse.Namespace) -> None:
    config = load_data_config(args.config)
    manifest = build_manifest(config)
    config.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    config.manifest_path.write_text(manifest.model_dump_json(indent=1) + "\n")
    LOGGER.info("wrote %s with %d pairs", config.manifest_path, len(manifest.pairs))


def _data_fetch(args: argparse.Namespace) -> None:
    config = load_data_config(args.config)
    fetch(config, load_manifest(config.manifest_path))


def _data_synthetic(args: argparse.Namespace) -> None:
    config = load_data_config(args.config)
    write_synthetic_dataset(config, SYNTHETIC_SIZE, SYNTHETIC_DATES, seed=0)
    LOGGER.info("wrote synthetic scenes to %s", config.processed_dir)


def _train(args: argparse.Namespace) -> None:
    config = load_train_config(args.config)
    if args.seed is not None:
        config = with_seed(config, args.seed)
        LOGGER.info("seed %d from the command line, writing to %s", args.seed, config.output_dir)
    state = train(config, resume_from=args.resume)
    LOGGER.info("best validation IoU %.4f at epoch %d", state.best_iou, state.best_epoch)


def _baseline(args: argparse.Namespace) -> None:
    run_baseline(read_config(args.config, BaselineConfig))


def _evaluate(args: argparse.Namespace) -> None:
    evaluate(read_config(args.config, EvaluateConfig))


def _figures(args: argparse.Namespace) -> None:
    for path in make_figures(read_config(args.config, EvaluateConfig)):
        LOGGER.info("wrote %s", path)


def _evaluate_seeds(args: argparse.Namespace) -> None:
    evaluate_seeds(read_config(args.config, SeedEvaluateConfig))


def _figures_seeds(args: argparse.Namespace) -> None:
    for path in make_seed_figures(read_config(args.config, SeedEvaluateConfig)):
        LOGGER.info("wrote %s", path)


def _complexity(args: argparse.Namespace) -> None:
    run_complexity(read_config(args.config, ComplexityConfig))


def _deploy(args: argparse.Namespace) -> None:
    for row in run_deployment(read_config(args.config, DeployConfig)):
        LOGGER.info("%s", row)


def _predict(args: argparse.Namespace) -> None:
    data = load_data_config(args.config)
    grid = load_manifest(data.manifest_path).grid.to_grid()
    estimate = predict_scene(args.checkpoint, args.scene, grid, args.output)
    print(json.dumps({"mask": str(args.output), **estimate.__dict__}))


def _scl_census(args: argparse.Namespace) -> None:
    config = load_data_config(args.config)
    with http_client() as client:
        reader = planetary_computer_reader(client, config.stac.token_url)
        path = run_census(config, args.date, args.output_dir, reader)
    LOGGER.info("wrote %s", path)


COMMANDS: tuple[tuple[str, Handler, str, Path | None], ...] = (
    (
        "data-manifest",
        _data_manifest,
        "Search scenes, screen clouds, checksum EMS products, pair and split.",
        DEFAULT_DATA_CONFIG,
    ),
    (
        "data-fetch",
        _data_fetch,
        "Download what the manifest lists; write one processed file per date.",
        DEFAULT_DATA_CONFIG,
    ),
    (
        "data-synthetic",
        _data_synthetic,
        "Write a small synthetic dataset with the real band layout.",
        None,
    ),
    (
        "baseline",
        _baseline,
        "Tune spectral-index thresholds on training dates and predict every date.",
        None,
    ),
    ("train", _train, "Train one model, keep the best checkpoint, predict every date.", None),
    (
        "evaluate",
        _evaluate,
        "Score predictions per date against EMS and bootstrap differences.",
        None,
    ),
    (
        "evaluate-seeds",
        _evaluate_seeds,
        "Score every seed of every method; mean, std and a seed-and-tile bootstrap.",
        None,
    ),
    (
        "scl-census",
        _scl_census,
        "Tabulate SCL classes inside and outside the EMS lava extent on one date.",
        DEFAULT_DATA_CONFIG,
    ),
    ("figures", _figures, "Draw the area-over-time figure and the test-date grid.", None),
    (
        "figures-seeds",
        _figures_seeds,
        "Draw test IoU per date for every run and the mean across seeds.",
        None,
    ),
    ("complexity", _complexity, "Count parameters and FLOPs of the configured models.", None),
    ("deploy", _deploy, "Export to ONNX, check parity with PyTorch and time ONNX Runtime.", None),
    (
        "predict",
        _predict,
        "Map a processed scene to a lava GeoTIFF and an area in hectares.",
        DEFAULT_DATA_CONFIG,
    ),
)


def build_parser() -> argparse.ArgumentParser:
    """Parser with one subcommand per pipeline stage."""
    parser = argparse.ArgumentParser(
        prog="lava",
        description="Map the 2021 La Palma lava flows from Sentinel-2 against Copernicus EMS.",
    )
    subparsers = parser.add_subparsers(required=True, metavar="command")
    commands: dict[str, argparse.ArgumentParser] = {}
    for name, handler, help_text, default in COMMANDS:
        command = subparsers.add_parser(name, help=help_text, description=help_text)
        command.add_argument(
            "--config",
            type=Path,
            required=default is None,
            default=default,
            help="YAML config" + (f" (default: {default})" if default else ""),
        )
        command.set_defaults(handler=handler)
        commands[name] = command
    commands["train"].add_argument(
        "--resume", type=Path, default=None, help="Checkpoint (last.pt) to continue from."
    )
    commands["train"].add_argument(
        "--seed",
        type=non_negative_int,
        default=None,
        help="Override the config seed; the output directory becomes <name>_seed<N>.",
    )
    commands["predict"].add_argument(
        "--checkpoint", type=Path, required=True, help="Trained best.pt."
    )
    commands["predict"].add_argument(
        "--scene", type=Path, required=True, help="Processed scene .npz from data-fetch."
    )
    commands["predict"].add_argument(
        "--output", type=Path, required=True, help="Output GeoTIFF path."
    )
    commands["scl-census"].add_argument(
        "--date",
        default=DEFAULT_CENSUS_DATE,
        help=f"Paired date to tabulate (default: {DEFAULT_CENSUS_DATE}).",
    )
    commands["scl-census"].add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_CENSUS_DIR,
        help=f"Where the CSV goes (default: {DEFAULT_CENSUS_DIR}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point of the `lava` command."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        args.handler(args)
    except FileNotFoundError as error:
        parser.exit(2, f"lava: error: {error}\n")
