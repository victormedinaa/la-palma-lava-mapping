"""ONNX export, numerical parity with PyTorch, and ONNX Runtime CPU latency."""

import csv
import json
import os
import platform
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from numpy.typing import NDArray

from fractal_transunet.config import DeployConfig
from fractal_transunet.provenance import write_run_record
from fractal_transunet.train import TrainedModel, load_trained

INPUT_NAME = "image"
OUTPUT_NAME = "logits"
P95 = 95
ALL_THREADS = 0


@dataclass(frozen=True)
class LatencyRow:
    """Median and 95th-percentile latency in milliseconds for one setting, batch 1."""

    model: str
    size: int
    threads: str
    median_ms: float
    p95_ms: float
    max_abs_logit_diff: float


def export_onnx(trained: TrainedModel, size: int, path: Path) -> None:
    """Export the eval-mode model for a fixed `(1, C, size, size)` input.

    The TorchScript-based exporter is used; drop-path is inactive in eval mode,
    so the graph holds only the mean joins. Shapes are fixed per file, which
    is why the tracer's warnings about shape-dependent Python branches are
    silenced here.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, len(trained.bands), size, size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", torch.jit.TracerWarning)  # type: ignore[attr-defined]
        torch.onnx.export(
            trained.model.eval(),
            (example,),
            str(path),
            dynamo=False,
            input_names=[INPUT_NAME],
            output_names=[OUTPUT_NAME],
        )


def session(path: Path, threads: int) -> ort.InferenceSession:
    """ONNX Runtime CPU session; `threads == 0` lets the runtime use all cores."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def max_logit_difference(trained: TrainedModel, path: Path, image: NDArray[np.float32]) -> float:
    """Largest absolute difference between PyTorch and ONNX Runtime logits on `image`."""
    with torch.no_grad():
        expected = trained.model.eval()(torch.from_numpy(image)).numpy()
    actual = session(path, ALL_THREADS).run([OUTPUT_NAME], {INPUT_NAME: image})[0]
    return float(np.abs(actual - expected).max())


def time_session(
    runtime: ort.InferenceSession, image: NDArray[np.float32], warmup: int, runs: int
) -> tuple[float, float]:
    """Median and p95 wall time in milliseconds after `warmup` untimed runs."""
    for _ in range(warmup):
        runtime.run([OUTPUT_NAME], {INPUT_NAME: image})
    times = np.empty(runs)
    for index in range(runs):
        started = time.perf_counter()
        runtime.run([OUTPUT_NAME], {INPUT_NAME: image})
        times[index] = (time.perf_counter() - started) * 1000
    return float(np.median(times)), float(np.percentile(times, P95))


def hardware() -> dict[str, object]:
    """CPU and runtime facts recorded next to latency numbers."""
    return {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "system": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "onnxruntime": ort.__version__,
        "torch": torch.__version__,
    }


def run_deployment(config: DeployConfig) -> list[LatencyRow]:
    """Export each checkpoint at each size, check parity, time single- and all-thread runs.

    Writes `config.yaml` and `provenance.json` first, then `latency.csv` and
    `hardware.json` into `config.output_dir`.
    """
    write_run_record(config, config.output_dir, config.seed)
    rng = np.random.default_rng(config.seed)
    rows: list[LatencyRow] = []
    for name, checkpoint in config.checkpoints.items():
        trained = load_trained(checkpoint)
        for size in config.sizes:
            path = config.output_dir / "onnx" / f"{name}_{size}.onnx"
            export_onnx(trained, size, path)
            image = rng.standard_normal((1, len(trained.bands), size, size)).astype(np.float32)
            difference = max_logit_difference(trained, path, image)
            if difference > config.tolerance:
                raise ValueError(
                    f"{name} at {size}: logit difference {difference} > {config.tolerance}"
                )
            for label, threads in (("1", 1), ("all", ALL_THREADS)):
                median, p95 = time_session(
                    session(path, threads), image, config.warmup_runs, config.timed_runs
                )
                rows.append(
                    LatencyRow(name, size, label, round(median, 2), round(p95, 2), difference)
                )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with (config.output_dir / "latency.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    (config.output_dir / "hardware.json").write_text(json.dumps(hardware(), indent=2) + "\n")
    return rows
