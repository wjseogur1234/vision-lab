from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from urllib.error import URLError

import pytest

from training import tracking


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


def test_tagged_mlflow_logger_sets_tags_and_logs_metrics_before_end_run(
    tmp_path: Path, monkeypatch
):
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
    monkeypatch.setattr(
        tracking.mlflow, "active_run", lambda: SimpleNamespace(info=SimpleNamespace(run_id="id"))
    )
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
        on_run_start=lambda run_id: events.append(("run_id", run_id)),
    )
    logger._handle_start(SimpleNamespace())
    logger._handle_end(SimpleNamespace(save_dir=str(save_dir)))

    assert events == [
        "super_start",
        ("run_id", "id"),
        ("set_tags", {"model": "yolox-s"}),
        ("config.yaml", {"seed": 42}),
        ("log_artifact", str(metrics_path)),
        "super_end",
    ]


@pytest.mark.parametrize("status", [200, 503])
def test_check_server_uses_health_url_and_timeout(monkeypatch, status):
    def urlopen(url, *, timeout):
        assert url == "http://mlflow:5000/health"
        assert timeout == 5
        return nullcontext(SimpleNamespace(status=status))

    monkeypatch.setattr(tracking, "urlopen", urlopen)
    if status == 200:
        tracking.check_server("http://mlflow:5000/")
    else:
        with pytest.raises(ConnectionError, match="HTTP 503"):
            tracking.check_server("http://mlflow:5000")


def test_check_server_reports_connection_failure(monkeypatch):
    def urlopen(url, *, timeout):
        raise URLError("offline")

    monkeypatch.setattr(tracking, "urlopen", urlopen)
    with pytest.raises(ConnectionError, match="offline"):
        tracking.check_server("http://mlflow:5000")
