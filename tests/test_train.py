import json

from fractal_transunet.config import RunConfig
from fractal_transunet.train import run

OVERFIT_DICE = 0.95


def test_overfit_two_images_reaches_high_dice(tmp_path):
    config = RunConfig(
        seed=0,
        image_size=32,
        train_images=2,
        val_images=2,
        base_filters=8,
        batch_size=2,
        epochs=150,
        learning_rate=3e-3,
        output_dir=tmp_path,
    )
    config_val = config.model_copy(update={"seed": 0})
    assert run(config_val) > OVERFIT_DICE


def test_run_writes_manifest(tmp_path):
    config = RunConfig(epochs=1, train_images=8, val_images=8, output_dir=tmp_path)
    run(config)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["seed"] == 0
    assert "torch" in manifest["packages"]
    assert (tmp_path / "config.yaml").is_file()
    assert (tmp_path / "last.pt").is_file()
