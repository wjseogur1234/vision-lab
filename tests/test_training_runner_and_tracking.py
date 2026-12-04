from pathlib import Path
from types import SimpleNamespace

import pytest

from training import runner, tracking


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


def test_make_loggers_handles_none_mlflow_and_unknown():
    assert tracking.make_loggers("none", None, "run1", {}, {}) == []

    loggers = tracking.make_loggers(
        kind="mlflow",
        experiment="ped/aihub101/phase1",
        run_name="yolox-s_mini",
        tags={"model": "yolox-s", "git_dirty": "false"},
        options={"uri": "http://mlflow:5000", "log_artifacts": True, "log_checkpoints": False},
    )
    assert len(loggers) == 1
    logger = loggers[0]
    assert isinstance(logger, tracking.TaggedMLflowLogger)
    assert logger.tracking_uri == "http://mlflow:5000"
    assert logger.experiment_name == "ped/aihub101/phase1"
    assert logger.run_name == "yolox-s_mini"
    assert logger.log_checkpoints is False
    assert logger.tags == {"model": "yolox-s", "git_dirty": "false"}

    with pytest.raises(ValueError, match="tracking kind"):
        tracking.make_loggers("wandb", "exp", "run1", {}, {})


def test_tagged_mlflow_logger_sets_tags_and_logs_metrics_before_end_run(tmp_path: Path, monkeypatch):
    events = []
    save_dir = tmp_path / "run"
    save_dir.mkdir()
    metrics_path = save_dir / "metrics.jsonl"
    metrics_path.write_text('{"epoch": 1}\n', encoding="utf-8")

    def fake_super_start(self, event):
        events.append("super_start")
        self._run_active = True

    def fake_super_end(self, event):
        events.append("super_end")
        self._run_active = False

    monkeypatch.setattr(tracking.MLflowLogger, "_handle_start", fake_super_start)
    monkeypatch.setattr(tracking.MLflowLogger, "_handle_end", fake_super_end)
    monkeypatch.setattr(tracking.mlflow, "set_tags", lambda tags: events.append(("set_tags", tags)))
    monkeypatch.setattr(
        tracking.mlflow, "log_artifact", lambda path: events.append(("log_artifact", path))
    )

    monkeypatch.setattr(tracking.mlflow, "log_dict", lambda cfg, path: events.append((path, cfg)))
    logger = tracking.TaggedMLflowLogger(
        experiment_name="exp",
        run_name="run1",
        log_artifacts=True,
        tags={"model": "yolox-s"},
        config={"seed": 42},
    )
    logger._handle_start(SimpleNamespace())
    logger._handle_end(SimpleNamespace(save_dir=str(save_dir)))

    assert events == [
        "super_start",
        ("set_tags", {"model": "yolox-s"}),
        ("config.yaml", {"seed": 42}),
        ("log_artifact", str(metrics_path)),
        "super_end",
    ]
