from pathlib import Path

import pytest
import yaml
from hydra import compose, initialize_config_dir


@pytest.mark.parametrize(
    ("overrides", "project"),
    [
        ([], "outputs/workspace/detect"),
        (["experiment=smoke"], "outputs/workspace/detect"),
        (["experiment=smoke", "tracking=mlflow"], "outputs/workspace/detect"),
        (["experiment=baseline"], "outputs/workspace/detect"),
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
    assert config.naming.variant is None
    assert config.hydra.sweep.dir.startswith("outputs/workspace/sweeps/detect/")
    assert config.hydra.sweep.subdir == ""


@pytest.mark.parametrize(
    ("overrides", "dataset", "tracking"),
    [
        ([], "aihub101-person-s2-location-v1", "mlflow"),
        (["experiment=baseline"], "aihub101-person-s2-location-v1", "mlflow"),
        (["experiment=smoke"], "aihub101-person-mini-s2-location-v2", "none"),
        (["data=person-2split"], "person-2split", "mlflow"),
        (["experiment=smoke", "data=person-mini-2split"], "person-mini-2split", "none"),
        (["experiment=smoke", "data=detect-person-all-mini"], "detect-person-all-mini", "none"),
        (["experiment=smoke", "tracking=mlflow"], "aihub101-person-mini-s2-location-v2", "mlflow"),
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
        assert config.tracking.experiment is None
        assert config.tracking.log_system_metrics is True


@pytest.mark.parametrize(
    ("model", "weights", "model_class", "size"),
    [
        ("yolox-s", "weights/LibreYOLOXs.pt", None, None),
        ("yolox-m", "weights/LibreYOLOXm.pt", None, None),
        ("yolo9-s", "weights/LibreYOLO9s.pt", None, None),
        ("yolo9-t", "weights/LibreYOLO9t.pt", None, None),
        ("yolo9_p2-s", "weights/LibreYOLO9s.pt", "LibreYOLO9P2", "s"),
        ("dfine-s", "weights/LibreDFINEs.pt", None, None),
        ("rfdetr-s", "weights/LibreRFDETRs.pt", None, None),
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


def test_dvc_pointers_distinguish_external_weights_from_training_snapshots():
    root = Path(__file__).resolve().parents[3]
    registry = yaml.safe_load((root / "configs/eval/models.yaml").read_text())["models"]
    for name, entry in registry.items():
        checkpoint = Path(entry["weights"])
        if entry["role"] == "initial_baseline":
            assert checkpoint.parent == Path("weights")
            pointer = yaml.safe_load((root / f"{checkpoint}.dvc").read_text())
            meta = pointer["meta"]
            assert checkpoint.name == pointer["outs"][0]["path"] == meta["source"]["filename"]
            assert meta["model_id"] == name
            assert meta["finetuning_epochs"] == 0
            assert meta["source"]["sha256"].startswith(entry["weights_sha256"])
        elif entry["role"] == "finetuned":
            assert checkpoint == Path(entry["train_run_dir"]) / "weights/best-epoch-0050.pt"
            best = yaml.safe_load((root / f"{checkpoint}.dvc").read_text())
            assert best["outs"][0]["path"] == checkpoint.name
            assert best["meta"]["model_id"] == name
            source = best["meta"]["source"]
            assert source["preserved_path"] == str(checkpoint)
            assert source["sha256"].startswith(entry["weights_sha256"])
            last = checkpoint.with_name("last-epoch-0050.pt")
            pointer = yaml.safe_load((root / f"{last}.dvc").read_text())
            meta = pointer["meta"]
            assert pointer["outs"][0]["path"] == last.name
            assert meta["source"]["preserved_path"] == str(last)
            assert meta["model_id"] == name.removesuffix(".best") + ".e50"
            assert meta["finetuning_epochs"] == 50
            assert source["run_id"] == meta["source"]["run_id"]
            assert source["epoch"] == meta["source"]["best_epoch"]
            origin = meta["initial_weights"]
            base = registry[origin["model_id"]]
            assert origin["path"] == base["weights"]
            assert origin["sha256"].startswith(base["weights_sha256"])


def test_p2_baseline_saves_transferred_weights_without_training():
    root = Path(__file__).resolve().parents[3]
    with initialize_config_dir(config_dir=str(root / "configs/train"), version_base=None):
        config = compose(config_name="train", overrides=["experiment=p2_baseline"])

    assert config.train.epochs == 0
    assert config.model.model_class == "LibreYOLO9P2"
    assert config.model.weights == "weights/LibreYOLO9s.pt"
    assert config.data == "detect-person-all-640-2split"
    assert config.tracking.kind == "none"
    assert config.resume is None


def test_default_preprocessing_dataset(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.chdir(root)
    with initialize_config_dir(config_dir=str(root / "configs/prep"), version_base=None):
        prep = compose(config_name="build_coco")
    assert prep.name is None
    assert prep.release == 1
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
