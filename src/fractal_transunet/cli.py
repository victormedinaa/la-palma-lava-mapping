"""Command-line interface: `lava <command> --config PATH`."""

import argparse
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from fractal_transunet.config import load_data_config
from fractal_transunet.data.manifest import load_manifest
from fractal_transunet.data.pipeline import build_manifest, fetch

LOGGER = logging.getLogger("fractal_transunet")
DEFAULT_DATA_CONFIG = Path("configs/data.yaml")


def _data_manifest(args: argparse.Namespace) -> None:
    config = load_data_config(args.config)
    manifest = build_manifest(config)
    config.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    config.manifest_path.write_text(manifest.model_dump_json(indent=1) + "\n")
    LOGGER.info("wrote %s with %d pairs", config.manifest_path, len(manifest.pairs))


def _data_fetch(args: argparse.Namespace) -> None:
    config = load_data_config(args.config)
    fetch(config, load_manifest(config.manifest_path))


def _add_command(
    subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]",
    name: str,
    handler: Callable[[argparse.Namespace], None],
    help_text: str,
    default_config: Path | None,
) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(name, help=help_text, description=help_text)
    parser.add_argument(
        "--config",
        type=Path,
        required=default_config is None,
        default=default_config,
        help="YAML config" + (f" (default: {default_config})" if default_config else ""),
    )
    parser.set_defaults(handler=handler)
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Parser with one subcommand per pipeline stage."""
    parser = argparse.ArgumentParser(
        prog="lava",
        description="Map the 2021 La Palma lava flows from Sentinel-2 against Copernicus EMS.",
    )
    subparsers = parser.add_subparsers(required=True, metavar="command")
    _add_command(
        subparsers,
        "data-manifest",
        _data_manifest,
        "Search scenes, screen clouds, checksum EMS products, pair and split; writes the manifest.",
        DEFAULT_DATA_CONFIG,
    )
    _add_command(
        subparsers,
        "data-fetch",
        _data_fetch,
        "Download what the committed manifest lists and write one processed file per date.",
        DEFAULT_DATA_CONFIG,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point of the `lava` command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args.handler(args)
