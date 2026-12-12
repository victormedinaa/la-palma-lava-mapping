"""Figures from evaluation outputs: lava area over time and a qualitative grid per test date."""

import csv
from collections import defaultdict
from datetime import date
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
from matplotlib.figure import Figure

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from fractal_transunet.config import EvaluateConfig, load_data_config
from fractal_transunet.data.attribution import SENTINEL_NOTICE, ems_notice, labelled_products
from fractal_transunet.data.manifest import DataManifest, load_manifest
from fractal_transunet.data.scenes import SceneArrays, to_reflectance
from fractal_transunet.inference import load_prediction
from fractal_transunet.runs import load_dates

RGB_BANDS = ("B04", "B03", "B02")
SWIR_BANDS = ("B12", "B11", "B08")
RGB_STRETCH = 0.25
SWIR_STRETCH = 0.5
INVALID_GREY = 0.6
DPI = 150
REFERENCE_COLOUR = "#222222"
CREDIT_FONT_SIZE = 6
CREDIT_MARGIN = 0.06


def _composite(
    scene: SceneArrays, bands: list[str], names: tuple[str, ...], stretch: float
) -> NDArray[np.float32]:
    reflectance = to_reflectance(scene.bands, scene.processing_baseline)
    stack = np.stack([reflectance[bands.index(name)] for name in names], axis=-1)
    return np.clip(stack / stretch, 0.0, 1.0)


def _mask_image(mask: NDArray[np.bool_], valid: NDArray[np.bool_]) -> NDArray[np.float32]:
    image = np.where(mask, 1.0, 0.0).astype(np.float32)
    image[~valid] = INVALID_GREY
    return image


def credit_line(manifest: DataManifest) -> str:
    """One-line source credit for a figure; empty for synthetic data.

    The EMS products are listed together inside one bracket to fit a figure
    footer; `data/ATTRIBUTION.md` gives the one-line-per-product form.
    """
    products = labelled_products(manifest)
    if not manifest.scenes or not products:
        return ""
    ems = ems_notice(", ".join(products))
    return f"{SENTINEL_NOTICE}. {ems}."


def _save(figure: Figure, credit: str, output: Path) -> None:
    figure.tight_layout()
    if credit:
        figure.subplots_adjust(bottom=CREDIT_MARGIN + figure.subplotpars.bottom)
        figure.text(0.01, 0.01, credit, fontsize=CREDIT_FONT_SIZE, color="0.35", wrap=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=DPI)
    plt.close(figure)


Series = dict[str, list[tuple[date, float]]]


def _read_areas(per_date_csv: Path) -> tuple[Series, dict[date, float], list[date]]:
    series: Series = defaultdict(list)
    reference: dict[date, float] = {}
    test_dates: list[date] = []
    with per_date_csv.open() as handle:
        for row in csv.DictReader(handle):
            day = date.fromisoformat(row["date"])
            series[row["method"]].append((day, float(row["predicted_ha"])))
            reference[day] = float(row["ems_ha"])
            if row["split"] == "test":
                test_dates.append(day)
    return series, reference, test_dates


def area_over_time(per_date_csv: Path, output: Path, credit: str) -> None:
    """Plot predicted and EMS lava area (valid pixels) per date, test dates shaded.

    `credit` is printed as a footer when not empty.
    """
    series, reference, test_dates = _read_areas(per_date_csv)
    figure, axis = plt.subplots(figsize=(7.5, 4.0))
    if test_dates:
        span = (mdates.date2num(min(test_dates)), mdates.date2num(max(test_dates)))
        axis.axvspan(*span, color="0.92", label="test dates")
    days = sorted(reference)
    axis.plot(
        mdates.date2num(days),
        [reference[d] for d in days],
        color=REFERENCE_COLOUR,
        linewidth=2.5,
        marker="o",
        label="EMS EMSR546",
    )
    for method, points in series.items():
        points.sort()
        axis.plot(
            mdates.date2num([p[0] for p in points]),
            [p[1] for p in points],
            marker=".",
            linewidth=1.2,
            label=method,
        )
    axis.set_ylabel("lava area over cloud-free pixels (ha)")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=8, ncol=2)
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    figure.autofmt_xdate()
    _save(figure, credit, output)


def _test_manifest(manifest: DataManifest) -> DataManifest:
    test_pairs = [pair for pair in manifest.pairs if pair.date in manifest.split.test]
    return manifest.model_copy(update={"pairs": test_pairs})


def qualitative_grid(config: EvaluateConfig, output: Path) -> None:
    """One row per test date: RGB, SWIR composite, EMS extent and every method's mask."""
    data = load_data_config(config.data_config)
    manifest = load_manifest(data.manifest_path)
    scenes = load_dates(data, manifest.split.test)
    columns = ["RGB", "B12 B11 B8", "EMS", *config.methods]
    figure, axes = plt.subplots(
        len(scenes), len(columns), figsize=(1.9 * len(columns), 1.9 * len(scenes)), squeeze=False
    )
    for row, scene in enumerate(scenes):
        valid = scene.valid
        panels = [
            _composite(scene, manifest.bands, RGB_BANDS, RGB_STRETCH),
            _composite(scene, manifest.bands, SWIR_BANDS, SWIR_STRETCH),
            _mask_image(scene.label > 0, valid),
            *(
                _mask_image(load_prediction(d / "predictions", scene.date), valid)
                for d in config.methods.values()
            ),
        ]
        for column, panel in enumerate(panels):
            axis = axes[row, column]
            axis.imshow(panel, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(columns[column], fontsize=8)
        axes[row, 0].set_ylabel(scene.date, fontsize=8)
    _save(figure, credit_line(_test_manifest(manifest)), output)


def make_figures(config: EvaluateConfig) -> list[Path]:
    """Write both figures into `config.figures_dir` and return their paths."""
    area = config.figures_dir / "area_over_time.png"
    grid = config.figures_dir / "test_dates_grid.png"
    manifest = load_manifest(load_data_config(config.data_config).manifest_path)
    area_over_time(config.output_dir / "per_date.csv", area, credit_line(manifest))
    qualitative_grid(config, grid)
    return [area, grid]
