import csv
import json
from pathlib import Path

import numpy as np
import yaml

from fractal_transunet.baseline import run_baseline
from fractal_transunet.config import (
    BaselineConfig,
    DeployConfig,
    EvaluateConfig,
    SeedEvaluateConfig,
    TrainConfig,
    load_data_config,
)
from fractal_transunet.data.manifest import scene_path
from fractal_transunet.data.scenes import SceneArrays, load_scene, save_scene
from fractal_transunet.deploy import run_deployment
from fractal_transunet.evaluate import evaluate
from fractal_transunet.figures import make_seed_figures
from fractal_transunet.seed_evaluation import evaluate_seeds
from fractal_transunet.synthetic import write_synthetic_dataset
from fractal_transunet.train import train

SMOKE_DATA = Path("configs/smoke/data.yaml")
DATES = 6


def data_config(tmp_path):
    raw = yaml.safe_load(SMOKE_DATA.read_text())
    raw.update(
        processed_dir=str(tmp_path / "data"),
        manifest_path=str(tmp_path / "data/manifest.json"),
        raw_dir=str(tmp_path / "raw"),
    )
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def train_config(data_path, name, output_dir, epochs):
    return TrainConfig.model_validate(
        {
            "data_config": data_path,
            "model": {"name": name, "base_width": 4, "fractal_depth": 2},
            "batch_size": 4,
            "max_epochs": epochs,
            "learning_rate": 0.002,
            "weight_decay": 0.0,
            "patience": 2,
            "output_dir": output_dir,
        }
    )


def test_synthetic_split_has_no_shared_dates(tmp_path):
    manifest = write_synthetic_dataset(load_data_config(data_config(tmp_path)), 64, DATES, seed=0)
    train_dates, val, test = (
        set(x) for x in (manifest.split.train, manifest.split.val, manifest.split.test)
    )
    assert not train_dates & val
    assert not train_dates & test
    assert not val & test
    assert max(train_dates) < min(val) <= max(val) < min(test)


def test_baseline_thresholds_ignore_test_dates(tmp_path):
    data_path = data_config(tmp_path)
    config = load_data_config(data_path)
    manifest = write_synthetic_dataset(config, 64, DATES, seed=0)
    baseline = BaselineConfig(
        data_config=data_path,
        indices=("darkening", "nhi_swir"),
        quantile_levels=101,
        output_dir=tmp_path / "b",
    )
    before = run_baseline(baseline)
    for date in [*manifest.split.val, *manifest.split.test]:
        path = scene_path(config.processed_dir, date)
        scene = load_scene(path)
        flipped = SceneArrays(
            scene.date,
            scene.processing_baseline,
            scene.bands[::-1].copy(),
            scene.valid,
            1 - scene.label,
        )
        save_scene(flipped, path)
    assert run_baseline(baseline) == before


def test_train_resume_evaluate_and_deploy_end_to_end(tmp_path):
    data_path = data_config(tmp_path)
    write_synthetic_dataset(load_data_config(data_path), 64, DATES, seed=0)
    runs = {}
    for name in ("unet", "fractal"):
        output = tmp_path / name
        assert train(train_config(data_path, name, output, 2), resume_from=None).epoch == 2
        resumed = train(train_config(data_path, name, output, 3), resume_from=output / "last.pt")
        assert resumed.epoch == 3
        assert json.loads((output / "provenance.json").read_text())["seed"] == 0
        runs[name] = output
    run_baseline(
        BaselineConfig(
            data_config=data_path,
            indices=("darkening",),
            quantile_levels=101,
            output_dir=tmp_path / "b",
        )
    )
    summary = evaluate(
        EvaluateConfig(
            data_config=data_path,
            methods={"darkening": tmp_path / "b/darkening", **runs},
            comparisons=(("fractal", "unet"),),
            bootstrap_resamples=50,
            output_dir=tmp_path / "evaluation",
            figures_dir=tmp_path / "figures",
        )
    )
    assert {row["method"] for row in summary} == {"darkening", "unet", "fractal"}
    with (tmp_path / "evaluation/per_date.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 3 * DATES
    seeds = SeedEvaluateConfig(
        data_config=data_path,
        runs={"darkening": (tmp_path / "b/darkening",), "models": tuple(runs.values())},
        comparisons=(("models", "darkening"),),
        bootstrap_resamples=50,
        output_dir=tmp_path / "seeds",
        figures_dir=tmp_path / "seed_figures",
    )
    seed_summary = evaluate_seeds(seeds)
    pooled = {s.method: s for s in seed_summary if s.scope == "pooled"}
    assert pooled["models"].runs == 2
    assert pooled["darkening"].iou_std is None
    assert json.loads((tmp_path / "seeds/provenance.json").read_text())["git_tracked_clean"] in (
        True,
        False,
    )
    assert all(path.stat().st_size > 0 for path in make_seed_figures(seeds))
    rows = run_deployment(
        DeployConfig(
            checkpoints={"fractal": runs["fractal"] / "best.pt"},
            sizes=(32, 48),
            tolerance=1e-4,
            warmup_runs=0,
            timed_runs=2,
            output_dir=tmp_path / "deploy",
        )
    )
    assert {row.size for row in rows} == {32, 48}
    assert json.loads((tmp_path / "deploy/provenance.json").read_text())["seed"] == 0
    assert all(
        np.isfinite(row.max_abs_logit_diff) and row.max_abs_logit_diff <= 1e-4 for row in rows
    )
