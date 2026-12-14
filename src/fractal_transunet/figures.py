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

from fractal_transunet.config import EvaluateConfig, SeedEvaluateConfig, load_data_config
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
GRID_DPI = 90
REFERENCE_COLOUR = "#222222"
CREDIT_FONT_SIZE = 6
CREDIT_MARGIN = 0.06
METHOD_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
METHOD_MARKERS = ("o", "s", "D", "^", "v")
SEED_MARKER_SIZE = 18
MEAN_MARKER_SIZE = 70
METHOD_SPREAD = 0.7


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


def _save(figure: Figure, credit: str, output: Path, dpi: int = DPI) -> None:
    figure.tight_layout()
    if credit:
        figure.subplots_adjust(bottom=CREDIT_MARGIN + figure.subplotpars.bottom)
        figure.text(0.01, 0.01, credit, fontsize=CREDIT_FONT_SIZE, color="0.35", wrap=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=dpi)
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
    """One row per test date: RGB, SWIR composite, EMS extent and every method's mask.

    Saved at `GRID_DPI`, below the other figures, so the PNG of the full
    eight-column grid stays under the 500 kB pre-commit size limit.
    """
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
    _save(figure, credit_line(_test_manifest(manifest)), output, GRID_DPI)


def make_figures(config: EvaluateConfig) -> list[Path]:
    """Write both figures into `config.figures_dir` and return their paths."""
    area = config.figures_dir / "area_over_time.png"
    grid = config.figures_dir / "test_dates_grid.png"
    manifest = load_manifest(load_data_config(config.data_config).manifest_path)
    area_over_time(config.output_dir / "per_date.csv", area, credit_line(manifest))
    qualitative_grid(config, grid)
    return [area, grid]


def _read_run_ious(per_run_csv: Path) -> tuple[dict[str, dict[str, list[float]]], list[str]]:
    by_method: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    scopes: list[str] = []
    with per_run_csv.open() as handle:
        for row in csv.DictReader(handle):
            by_method[row["method"]][row["scope"]].append(float(row["iou"]))
            if row["scope"] not in scopes:
                scopes.append(row["scope"])
    return by_method, scopes


def seed_iou_by_date(per_run_csv: Path, output: Path, credit: str) -> None:
    """Test IoU per date and pooled: one small marker per run, a large one for the run mean.

    Methods are told apart by colour and marker shape; `credit` is printed as
    a footer when not empty.
    """
    by_method, scopes = _read_run_ious(per_run_csv)
    figure, axis = plt.subplots(figsize=(9.0, 4.0))
    step = METHOD_SPREAD / max(len(by_method), 1)
    for index, (method, per_scope) in enumerate(by_method.items()):
        colour = METHOD_COLOURS[index % len(METHOD_COLOURS)]
        marker = METHOD_MARKERS[index % len(METHOD_MARKERS)]
        offset = (index - (len(by_method) - 1) / 2) * step
        for position, scope in enumerate(scopes):
            values = per_scope[scope]
            x = position + offset
            axis.scatter(
                [x] * len(values),
                values,
                s=SEED_MARKER_SIZE,
                marker=marker,
                facecolors="none",
                edgecolors=colour,
                linewidths=1.0,
            )
            axis.scatter(
                [x],
                [float(np.mean(values))],
                s=MEAN_MARKER_SIZE,
                marker=marker,
                color=colour,
                edgecolors="white",
                linewidths=1.5,
                label=f"{method} (n={len(values)})" if position == 0 else None,
            )
    axis.set_xticks(range(len(scopes)), scopes)
    axis.set_ylabel("test IoU against EMS")
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", color="0.9")
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        frameon=False,
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        title="hollow: one run\nfilled: mean over runs",
        title_fontsize=8,
    )
    _save(figure, credit, output)


def make_seed_figures(config: SeedEvaluateConfig) -> list[Path]:
    """Write the seed IoU figure into `config.figures_dir` and return its path."""
    output = config.figures_dir / "seed_iou_by_date.png"
    manifest = load_manifest(load_data_config(config.data_config).manifest_path)
    credit = credit_line(_test_manifest(manifest))
    seed_iou_by_date(config.output_dir / "per_run.csv", output, credit)
    return [output]
