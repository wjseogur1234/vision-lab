from pathlib import Path
from types import SimpleNamespace

import pytest

from training import runner


def test_free_run_name_increments_version(tmp_path: Path):
    assert runner.free_run_name(tmp_path, "yolox-s_mini") == "yolox-s_mini"

    (tmp_path / "yolox-s_mini").mkdir()
    assert runner.free_run_name(tmp_path, "yolox-s_mini") == "yolox-s_mini-v2"

    (tmp_path / "yolox-s_mini-v2").mkdir()
    assert runner.free_run_name(tmp_path, "yolox-s_mini") == "yolox-s_mini-v3"
    assert runner.free_run_name(tmp_path, "yolox-s_mini-v2") == "yolox-s_mini-v3"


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
