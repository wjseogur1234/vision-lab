from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir


@pytest.mark.parametrize(
    ("overrides", "project"),
    [
        ([], "outputs/runs/detect"),
        (["experiment=smoke"], "outputs/smoke"),
        (["experiment=smoke", "tracking=mlflow"], "outputs/smoke"),
        (["experiment=baseline"], "outputs/runs/detect"),
        (["experiment=smoke", "project=outputs/custom"], "outputs/custom"),
        (["project=outputs/custom"], "outputs/custom"),
    ],
)
def test_training_output_defaults(monkeypatch, overrides, project):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)

    with initialize_config_dir(config_dir=str(root / "configs/train"), version_base=None):
        config = compose(config_name="train", overrides=overrides, return_hydra_config=True)

    assert config.task == "detect"
    assert config.project == project
    assert config.resume is None
    assert config.name is None
    assert config.hydra.sweep.dir.startswith("outputs/sweeps/")
    assert config.hydra.sweep.subdir == ""


@pytest.mark.parametrize(
    ("overrides", "dataset", "tracking"),
    [
        ([], "person", "mlflow"),
        (["experiment=baseline"], "person", "mlflow"),
        (["experiment=smoke"], "person-mini", "none"),
        (["experiment=smoke", "tracking=mlflow"], "person-mini", "mlflow"),
    ],
)
def test_training_dataset_and_tracking(monkeypatch, overrides, dataset, tracking):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)
    with initialize_config_dir(config_dir=str(root / "configs/train"), version_base=None):
        config = compose(config_name="train", overrides=overrides)
    assert config.data == dataset
    assert config.tracking.kind == tracking
    if tracking == "mlflow":
        assert config.tracking.experiment == "person-detection"
        assert config.tracking.log_system_metrics is True


def test_default_preprocessing_dataset(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)
    with initialize_config_dir(config_dir=str(root / "configs/prep"), version_base=None):
        prep = compose(config_name="build_coco")
    assert prep.name == "person"
