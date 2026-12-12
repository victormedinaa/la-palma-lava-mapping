import json
from pathlib import Path

import pytest
import yaml

from fractal_transunet.cli import build_parser, main
from fractal_transunet.config import (
    EvaluateConfig,
    TrainConfig,
    load_data_config,
    load_train_config,
    read_config,
    with_seed,
)
from fractal_transunet.synthetic import write_synthetic_dataset

SMOKE_DATA = Path("configs/smoke/data.yaml")
HEADLINE_UNET = Path("configs/train/unet.yaml")


def test_train_parses_seed_and_defaults_to_none():
    parser = build_parser()
    assert parser.parse_args(["train", "--config", "x.yaml", "--seed", "2"]).seed == 2
    assert parser.parse_args(["train", "--config", "x.yaml"]).seed is None


@pytest.mark.parametrize("value", ["-1", "two"])
def test_train_rejects_bad_seed(value):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", "--config", "x.yaml", "--seed", value])


@pytest.mark.parametrize(
    ("output_dir", "seed", "expected"),
    [
        ("results/runs/unet_seed1", 2, "results/runs/unet_seed2"),
        ("results/runs/unet_seed1", 1, "results/runs/unet_seed1"),
        ("results/runs/unet_seed10", 3, "results/runs/unet_seed3"),
        ("results/smoke/runs/fractal", 3, "results/smoke/runs/fractal_seed3"),
    ],
)
def test_with_seed_renames_output_dir(output_dir, seed, expected):
    raw = yaml.safe_load(HEADLINE_UNET.read_text()) | {"output_dir": output_dir}
    config = with_seed(TrainConfig.model_validate(raw), seed)
    assert config.seed == seed
    assert config.output_dir == Path(expected)


def small_train_config(tmp_path):
    data = yaml.safe_load(SMOKE_DATA.read_text()) | {
        "processed_dir": str(tmp_path / "data"),
        "manifest_path": str(tmp_path / "data/manifest.json"),
        "raw_dir": str(tmp_path / "raw"),
    }
    data_path = tmp_path / "data.yaml"
    data_path.write_text(yaml.safe_dump(data))
    write_synthetic_dataset(load_data_config(data_path), 64, 6, seed=0)
    train = {
        "seed": 0,
        "data_config": str(data_path),
        "model": {"name": "unet", "base_width": 4},
        "batch_size": 4,
        "max_epochs": 1,
        "learning_rate": 0.002,
        "weight_decay": 0.0,
        "patience": 1,
        "output_dir": str(tmp_path / "runs/unet_seed0"),
    }
    train_path = tmp_path / "train.yaml"
    train_path.write_text(yaml.safe_dump(train))
    return train_path


def test_cli_seed_runs_write_distinct_directories_with_the_seed_recorded(tmp_path):
    train_path = small_train_config(tmp_path)
    for seed in (2, 3):
        main(["train", "--config", str(train_path), "--seed", str(seed)])
    for seed in (2, 3):
        run = tmp_path / f"runs/unet_seed{seed}"
        resolved = yaml.safe_load((run / "config.yaml").read_text())
        assert resolved["seed"] == seed
        assert resolved["output_dir"] == str(run)
        assert json.loads((run / "provenance.json").read_text())["seed"] == seed
        assert json.loads((run / "summary.json").read_text())["seed"] == seed
        assert (run / "best.pt").is_file()
    assert not (tmp_path / "runs/unet_seed0").exists()


def test_multi_seed_evaluation_config_points_at_the_seed_override_directories():
    methods = read_config(Path("configs/evaluate_seeds.yaml"), EvaluateConfig).methods
    for model in ("unet", "transunet", "fractal"):
        headline = load_train_config(Path(f"configs/train/{model}.yaml"))
        assert headline.seed == 1
        for seed in (1, 2, 3):
            assert methods[f"{model}_seed{seed}"] == with_seed(headline, seed).output_dir
