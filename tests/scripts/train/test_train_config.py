from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir


@pytest.mark.parametrize(
    ("overrides", "project"),
    [
        ([], "outputs/runs/detect/train"),
        (["experiment=smoke"], "outputs/runs/detect/smoke"),
        (["experiment=smoke", "tracking=mlflow"], "outputs/runs/detect/smoke"),
        (["experiment=baseline"], "outputs/runs/detect/train"),
        (["experiment=smoke", "project=outputs/custom"], "outputs/custom"),
        (["project=outputs/custom"], "outputs/custom"),
    ],
)
def test_training_output_defaults(monkeypatch, overrides, project):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.chdir(root)

    with initialize_config_dir(config_dir=str(root / "configs/train"), version_base=None):
        config = compose(config_name="train", overrides=overrides, return_hydra_config=True)

    assert config.task == "detect"
    assert config.project == project
    assert config.resume is None
    assert config.name is None
    assert config.hydra.sweep.dir.startswith("outputs/runs/detect/sweeps/")
    assert config.hydra.sweep.subdir == ""


@pytest.mark.parametrize(
    ("overrides", "dataset", "tracking"),
    [
        ([], "person-2split", "mlflow"),
        (["experiment=baseline"], "person-2split", "mlflow"),
        (["experiment=smoke"], "person-mini-2split", "none"),
        (["experiment=smoke", "data=detect-person-all-mini"], "detect-person-all-mini", "none"),
        (["experiment=smoke", "tracking=mlflow"], "person-mini-2split", "mlflow"),
    ],
)
def test_training_dataset_and_tracking(monkeypatch, overrides, dataset, tracking):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.chdir(root)
    with initialize_config_dir(config_dir=str(root / "configs/train"), version_base=None):
        config = compose(config_name="train", overrides=overrides)
    assert config.data == dataset
    assert config.tracking.kind == tracking
    if tracking == "mlflow":
        assert config.tracking.experiment == "person-detection/train"
        assert config.tracking.log_system_metrics is True


@pytest.mark.parametrize(
    ("model", "weights", "model_class", "size"),
    [
        ("yolox-s", "weights/baseline/v1/yolox-s.pt", None, None),
        ("yolo9_p2-s", "weights/baseline/v1/yolo9-s.pt", "LibreYOLO9P2", "s"),
    ],
)
def test_model_weights_and_transfer_class(monkeypatch, model, weights, model_class, size):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.chdir(root)
    with initialize_config_dir(config_dir=str(root / "configs/train"), version_base=None):
        config = compose(config_name="train", overrides=[f"model={model}"])
    assert config.model.id == model
    assert config.model.weights == weights
    assert config.model.get("model_class") == model_class
    assert config.model.get("size") == size


def test_p2_baseline_saves_transferred_weights_without_training():
    root = Path(__file__).resolve().parents[3]
    with initialize_config_dir(config_dir=str(root / "configs/train"), version_base=None):
        config = compose(config_name="train", overrides=["experiment=p2_baseline"])

    assert config.train.epochs == 0
    assert config.model.model_class == "LibreYOLO9P2"
    assert config.model.weights == "weights/baseline/v1/yolo9-s.pt"
    assert config.data == "detect-person-all-640-2split"
    assert config.tracking.kind == "none"
    assert config.resume is None


def test_default_preprocessing_dataset(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.chdir(root)
    with initialize_config_dir(config_dir=str(root / "configs/prep"), version_base=None):
        prep = compose(config_name="build_coco")
    assert prep.name == "person-2split"
    assert prep.class_name == "person"
    assert list(prep.split_plan.splits) == ["train", "val"]


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_original_split_plans_remain_single_source(version):
    root = Path(__file__).resolve().parents[3]
    with initialize_config_dir(config_dir=str(root / "configs/prep"), version_base=None):
        prep = compose(config_name="build_coco", overrides=[
            "name=person", f"splits@split_plan=aihub101-ped-{version}.splits",
        ])
    assert prep.split_plan.unit == "location"
    assert set(prep.split_plan.splits) == {"train", "val", "test"}
    assert "child_zone" not in prep.split_plan
