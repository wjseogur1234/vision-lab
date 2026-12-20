"""데이터셋이나 학습을 실행하지 않고 내보내기 계약을 확인한다."""

from pathlib import Path
from types import SimpleNamespace

import mlflow
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from infer import export
from infer.schema import Detection
from utils.file_io import sha256_file, write_json, write_yaml
from workflows.export import release_filename, run_export

ROOT = Path(__file__).resolve().parents[3]
MODEL = "yolo9_p2-s.12345678.best"


@pytest.fixture
def setup_export(tmp_path):
    with initialize_config_dir(config_dir=str(ROOT / "configs/export"), version_base=None):
        cfg = compose(config_name="export", overrides=[f"model_id={MODEL}"])
        options = OmegaConf.to_container(cfg, resolve=True)
    run = Path("outputs/runs/detect/2026-12-08-21-29-38-000000")
    checkpoint = run / "weights/best-epoch-0050.pt"
    path = tmp_path / checkpoint
    path.parent.mkdir(parents=True)
    torch.save({
        "schema_version": "1.0", "libreyolo_version": "1.8.0", "task": "detect",
        "model_family": "yolo9_p2", "size": "s", "imgsz": 640, "epoch": 29,
        "nc": 1, "names": {0: "person"}, "letterbox_pad": "topleft",
        "model": {"x": torch.tensor([1.0])}, "train_model": {"x": torch.tensor([0.0])},
        "config": {"dir": "/private/path"}, "optimizer": {}, "rng_state": {},
        "ema": {}, "ema_updates": 234, "scaler": {}, "loss": 0.4,
    }, path)
    write_json(path.parents[1] / "run.json", {
        "kind": "train", "status": "completed", "run_id": "12345678-abcd",
        "model": "yolo9_p2-s", "dataset": {"name": "detect-person-all-640"},
        "training": {"batch": 16, "epochs": 100},
    })
    digest = sha256_file(path)
    entry = {
        "role": "finetuned", "model": "yolo9_p2-s", "weights": str(checkpoint),
        "class_map": {0: 1}, "weights_sha256": digest[:12], "train_run_dir": str(run),
        "registry_version": "2",
    }
    write_yaml(tmp_path / options["registry"], {"models": {MODEL: entry}})
    options["verification"]["images"] = ["example.png"]
    return options, path


def test_preview_does_not_create_output_or_need_images(setup_export, tmp_path):
    cfg, p = setup_export
    result = run_export(cfg, tmp_path)
    assert result["dry_run"] is True and not result["exists"]
    assert result["source_sha256"] == sha256_file(p)
    assert Path(result["output"]).name == "detect-person-all-640_finetuned_yolo9-p2-s_30ep_bs16.pt"
    assert not (tmp_path / "outputs/models").exists()
    with pytest.raises(ValueError, match="보호 대상"):
        run_export(dict(cfg, output_dir="outputs/runs/detect"), tmp_path)
    with pytest.raises(ValueError, match="하나만"):
        run_export(dict(cfg, version=2), tmp_path)
    with pytest.raises(ValueError, match="하나만"):
        run_export(dict(cfg, model_id=None), tmp_path)


def test_filename_uses_step_only_when_recorded():
    record = {"dataset": {"name": "roads"}, "model": "yolo9-s"}
    name = release_filename(
        record, {"global_step": 1700, "epoch": 40}, variant="aug-mixup", include_batch=False
    )
    assert name == "roads_finetuned_aug-mixup_yolo9-s_1700step.pt"
    with pytest.raises(ValueError, match="에폭"):
        release_filename(record, {"ema_updates": 3}, variant=None, include_batch=False)
    with pytest.raises(ValueError):
        release_filename(record, {"epoch": 2}, variant="../bad", include_batch=False)


@pytest.mark.parametrize("selector", [{"version": 2}, {"alias": "demo"}])
def test_registry_is_read_only_and_checks_sha(setup_export, tmp_path, monkeypatch, selector):
    cfg, p = setup_export
    cfg.update(selector, model_id=None)
    tags = {
        "model.id": MODEL, "model.weights": str(p.relative_to(tmp_path)),
        "model.weights_sha256": sha256_file(p),
    }

    def lookup(name, value):
        assert name == "person-detector" and value in ("2", "demo")
        return SimpleNamespace(version="2", tags=tags)

    client = SimpleNamespace(get_model_version=lookup, get_model_version_by_alias=lookup)
    monkeypatch.setattr(mlflow, "MlflowClient", lambda tracking_uri: client)
    assert run_export(cfg, tmp_path)["model_id"] == MODEL
    tags["model.weights_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="MLflow"):
        run_export(cfg, tmp_path)


def test_verified_export_strips_training_and_never_overwrites(setup_export, tmp_path, monkeypatch):
    cfg, source = setup_export
    before = source.read_bytes()
    Image.new("RGB", (48, 32)).save(tmp_path / "example.png")
    paths = []

    def predict(spec, images, imgsz, device):
        paths.append(spec.weights)
        assert len(images) == 1 and imgsz == 640
        return [[Detection(1, [1, 2, 3, 4], 0.8)]]

    monkeypatch.setattr(export, "_predictions", predict)
    cfg["dry_run"] = False
    result = run_export(cfg, tmp_path)
    assert paths[0] == source and len(paths) == 2
    output = Path(result["output"])
    assert not paths[1].exists()
    data = torch.load(output, weights_only=True)
    assert data["model"]["x"].item() == 1.0
    assert data["letterbox_pad"] == "topleft"
    assert not data.keys() & {
        "optimizer", "ema", "train_model", "config", "epoch", "rng_state", "loss", "scaler"
    }
    assert b"/private/path" not in output.read_bytes()
    assert source.read_bytes() == before
    with pytest.raises(FileExistsError):
        run_export(cfg, tmp_path)
    assert sha256_file(output) == result["sha256"]


def test_disagreeing_predictions_do_not_publish_a_file(setup_export, tmp_path, monkeypatch):
    cfg, source = setup_export
    Image.new("RGB", (32, 32)).save(tmp_path / "example.png")

    def predict(spec, *args):
        score = 0.9 if spec.weights == source else 0.8
        return [[Detection(1, [1, 2, 3, 4], score)]]

    monkeypatch.setattr(export, "_predictions", predict)
    with pytest.raises(ValueError, match="검출 결과"):
        run_export(dict(cfg, dry_run=False), tmp_path)
    assert not list((tmp_path / "outputs/models").iterdir())
