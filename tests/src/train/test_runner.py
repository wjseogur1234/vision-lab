from pathlib import Path
from types import SimpleNamespace

import pytest

from train import runner


def test_runner_train_validates_weights_and_enforces_cache_false(tmp_path: Path, monkeypatch):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("", encoding="utf-8")
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()

    with pytest.raises(ValueError, match="파일이 아닙니다"):
        runner.train(weights_dir, data_yaml, {}, [])

    weights = tmp_path / "nested" / "model.pt"
    with pytest.raises(ValueError, match="cache"):
        runner.train(weights, data_yaml, {"cache": "disk"}, [])

    calls = []

    class FakeModel:
        def __init__(self, path: str):
            self.path = path

        def train(self, **kwargs):
            calls.append((self.path, kwargs))
            return {"best_epoch": 1, "best_mAP50": 0.5}

    monkeypatch.setattr(runner, "LibreYOLO", FakeModel)

    result = runner.train(weights, data_yaml, {"epochs": 1, "resume": False}, ["L"])
    assert weights.parent.is_dir()
    assert result == {"best_epoch": 1, "best_mAP50": 0.5}
    assert calls[0][0] == str(weights)
    assert calls[0][1]["cache"] is False
    assert calls[0][1]["exist_ok"] is False
    assert calls[0][1]["loggers"] == ["L"]

    runner.train(weights, data_yaml, {"epochs": 2, "resume": True}, [])
    assert calls[1][1]["exist_ok"] is True

    runner.train(weights, data_yaml, {"epochs": 2, "resume": False, "exist_ok": True}, [])
    assert calls[2][1]["exist_ok"] is True


def test_runner_builds_empty_model_and_transfers_weights(tmp_path: Path, monkeypatch):
    weights = tmp_path / "LibreYOLO9s.pt"
    data_yaml = tmp_path / "data.yaml"
    calls = []

    class FakeP2:
        def __init__(self, model_path, size):
            calls.append(("init", model_path, size))

        def train(self, **kwargs):
            calls.append(("train", kwargs["pretrained"], kwargs["resume"]))
            return {}

    def factory_must_not_run(path):
        raise AssertionError("model_class가 있으면 LibreYOLO()를 쓰지 않는다.")

    monkeypatch.setattr(runner, "libreyolo", SimpleNamespace(LibreYOLO9P2=FakeP2))
    monkeypatch.setattr(runner, "LibreYOLO", factory_must_not_run)

    runner.train(
        weights, data_yaml, {"resume": False}, [], model_class="LibreYOLO9P2", size="s"
    )
    assert calls == [("init", None, "s"), ("train", str(weights), False)]


@pytest.mark.parametrize(
    ("options", "model_class", "size", "error", "message"),
    [
        ({"pretrained": "x.pt"}, None, None, ValueError, "pretrained"),
        ({"resume": "last.pt"}, "LibreYOLO9P2", "s", ValueError, "재개"),
        ({}, "LibreYOLO9P2", None, ValueError, "size"),
        ({}, "NotAModel", "s", TypeError, "찾을 수 없습니다"),
    ],
)
def test_runner_rejects_invalid_transfer_options(
    tmp_path: Path, monkeypatch, options, model_class, size, error, message
):
    monkeypatch.setattr(runner, "libreyolo", SimpleNamespace(LibreYOLO9P2=object))
    with pytest.raises(error, match=message):
        runner.train(
            tmp_path / "w.pt", tmp_path / "d.yaml", options, [],
            model_class=model_class, size=size,
        )


def test_runner_reports_start_epoch_and_keeps_other_callbacks(tmp_path: Path, monkeypatch):
    events = []

    class ExistingCallback:
        def on_train_start(self, event):
            events.append(("existing", event.start_epoch))

    class FakeModel:
        def __init__(self, weights):
            pass

        def train(self, callbacks, **kwargs):
            for callback in callbacks:
                callback.on_train_start(SimpleNamespace(start_epoch=2))
            return {}

    monkeypatch.setattr(runner, "LibreYOLO", FakeModel)
    runner.train(
        tmp_path / "model.pt",
        tmp_path / "data.yaml",
        {"callbacks": ExistingCallback()},
        [],
        on_start=lambda epoch: events.append(("project", epoch)),
    )

    assert events == [("existing", 2), ("project", 2)]


def test_build_train_call_uses_saved_values():
    config = {
        "model": {"weights": "weights/model.pt"},
        "data_config_dir": "configs/data",
        "data": "mini",
        "train": {"epochs": 1, "batch": 8},
        "seed": 13,
    }

    weights, data_yaml, options = runner.build_train_call(config)

    assert weights == Path("weights/model.pt")
    assert data_yaml == Path("configs/data/mini.yaml")
    assert options == {"epochs": 1, "batch": 8, "seed": 13}


def test_saved_baseline_path_resolves_after_move(tmp_path):
    old = tmp_path / "weights/baseline/yolo9-s.pt"
    moved = old.parent / "v1" / old.name
    moved.parent.mkdir(parents=True)
    moved.write_bytes(b"weights")
    config = {
        "model": {"weights": str(old)},
        "data_config_dir": "configs/data",
        "data": "mini",
        "train": {},
        "seed": 0,
    }
    assert runner.build_train_call(config)[0] == moved
    old.write_bytes(b"local weights")
    assert runner.build_train_call(config)[0] == old


def test_transferred_baseline_precedes_training_and_periodic_checkpoints_are_archived(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    weights.mkdir()
    baseline = tmp_path / "baselines" / "initial.pt"

    class FakeP2:
        def __init__(self, model_path, size):
            self.state = None

        def save(self, filename):
            Path(filename).write_bytes(self.state)

        def train(self, pretrained, callbacks, **kwargs):
            self.state = b"transferred"
            (callback,) = callbacks
            callback.on_train_start(SimpleNamespace(start_epoch=1))
            self.state = b"trained"
            for name in ["last.pt", "best.pt", "epoch_10.pt"]:
                (weights / name).write_bytes(self.state)
            callback.on_train_epoch_end(SimpleNamespace(save_dir=tmp_path, epoch=10))
            return {}

    monkeypatch.setattr(runner.libreyolo, "LibreYOLO9P2", FakeP2)
    runner.train(
        tmp_path / "donor.pt", tmp_path / "data.yaml", {}, [],
        model_class="LibreYOLO9P2", size="s", baseline_path=baseline,
    )
    assert baseline.read_bytes() == b"transferred"
    assert (weights / "checkpoint/epoch_10.pt").read_bytes() == b"trained"
    assert not (weights / "epoch_10.pt").exists()
    assert (weights / "last.pt").is_file()
    assert (weights / "best.pt").is_file()
    config = {
        "model": {"weights": str(weights / "epoch_10.pt")},
        "data": "d",
        "data_config_dir": ".",
        "train": {},
        "seed": 0,
    }
    assert runner.build_train_call(config)[0] == weights / "checkpoint/epoch_10.pt"


@pytest.mark.parametrize(
    ("name", "published"),
    [
        ("yolox-s", "LibreYOLOXs"),
        ("yolo9-s", "LibreYOLO9s"),
        ("dfine-s", "LibreDFINEs"),
        ("rfdetr-s", "LibreRFDETRs"),
        ("yolox-m", "LibreYOLOXm"),
        ("yolo9-t", "LibreYOLO9t"),
    ],
)
def test_missing_baseline_download_uses_published_filename(tmp_path, monkeypatch, name, published):
    weights = tmp_path / "weights" / "baseline" / "v1" / f"{name}.pt"
    downloads = []

    def download(url, path, *, verify):
        downloads.append((url, path))
        assert callable(verify)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"weights")

    if name == "rfdetr-s":
        # 가중치 다운로드에는 RF-DETR 학습 모듈이 필요 없다.
        monkeypatch.setattr(runner, "libreyolo", SimpleNamespace())
    monkeypatch.setattr(runner, "download_url_to_path", download)
    runner._download_missing_baseline(weights)
    runner._download_missing_baseline(weights)
    assert len(downloads) == 1
    url, destination = downloads[0]
    assert url.endswith(f"/{published}.pt")
    assert destination == weights
