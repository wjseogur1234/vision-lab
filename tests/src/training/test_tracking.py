import os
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
        experiment="person-detection",
        run_name="run-001",
        tags={"model": "yolox-s", "git_dirty": "false"},
        options={"uri": "http://mlflow:5000", "log_artifacts": True, "log_checkpoints": False},
    )
    assert len(loggers) == 1
    logger = loggers[0]
    assert isinstance(logger, tracking.TaggedMLflowLogger)
    assert logger.tracking_uri == "http://mlflow:5000"
    assert logger.experiment_name == "person-detection"
    assert logger.run_name == "run-001"
    assert logger.log_checkpoints is False
    assert logger.tags == {"model": "yolox-s", "git_dirty": "false"}

    with pytest.raises(ValueError, match="tracking kind"):
        tracking.make_loggers("wandb", "exp", "run1", {}, {})


@pytest.mark.parametrize(
    ("enabled", "inherited", "expected"),
    [(True, "false", "true"), (False, "true", "false"), (None, "true", "true")],
)
def test_new_run_scopes_system_metrics_to_libreyolo_start(monkeypatch, enabled, inherited, expected):
    key = "MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING"
    monkeypatch.setenv(key, inherited)
    options = {} if enabled is None else {"log_system_metrics": enabled}
    (logger,) = tracking.make_loggers("mlflow", None, "smoke", {}, options)

    def start_run(**kwargs):
        assert os.environ[key] == expected
        raise RuntimeError("offline")

    monkeypatch.setattr(tracking.mlflow, "start_run", start_run)
    with pytest.raises(RuntimeError, match="offline"):
        logger._handle_start(SimpleNamespace())
    assert os.environ[key] == inherited


def test_tagged_mlflow_logger_sets_tags_and_logs_metrics_before_end_run(
    tmp_path: Path, monkeypatch
):
    events = []
    save_dir = tmp_path / "run"
    save_dir.mkdir()
    metrics_path = save_dir / "metrics.jsonl"
    metrics_path.write_text('{"epoch": 1}\n', encoding="utf-8")
    applied_config = save_dir / "train_config.yaml"
    applied_config.write_text("batch: 8\n", encoding="utf-8")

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
    event = SimpleNamespace(save_dir=str(save_dir))
    logger._handle_start(event)
    start_events = [
        "super_start",
        ("run_id", "id"),
        ("set_tags", {"model": "yolox-s"}),
        ("config.yaml", {"seed": 42}),
        ("log_artifact", str(applied_config)),
    ]
    assert events == start_events

    logger._handle_end(event)
    assert events == [
        *start_events,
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


def test_check_run_limits_requests_and_restores_environment(monkeypatch):
    def check_server(uri, timeout):
        assert uri == "http://mlflow:5000"
        assert timeout == 5

    class FakeClient:
        def __init__(self, tracking_uri):
            assert tracking_uri == "http://mlflow:5000"

        def get_run(self, run_id):
            assert run_id == "id"
            assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "5"
            assert os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] == "0"
            raise ValueError("missing")

    monkeypatch.setattr(tracking, "check_server", check_server)
    monkeypatch.setattr(tracking.mlflow, "MlflowClient", FakeClient)
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "90")
    monkeypatch.delenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", raising=False)
    with pytest.raises(ValueError, match="missing"):
        tracking.check_run("http://mlflow:5000", "id")

    assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "90"
    assert "MLFLOW_HTTP_REQUEST_MAX_RETRIES" not in os.environ


@pytest.mark.parametrize("enabled", [True, False, None])
def test_resume_logger_reuses_run_without_relogging_initial_artifacts(
    tmp_path, monkeypatch, enabled
):
    (tmp_path / "train_config.yaml").touch()
    (tmp_path / "metrics.jsonl").touch()
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "best.pt").touch()
    calls = []

    def initial_only(*args, **kwargs):
        pytest.fail("재개에서 최초 실행 정보를 기록했다.")

    for method in ["log_params", "set_tags", "log_dict", "set_experiment"]:
        monkeypatch.setattr(tracking.mlflow, method, initial_only)
    monkeypatch.setattr(tracking.mlflow, "set_tracking_uri", lambda uri: calls.append(uri))
    monkeypatch.setattr(tracking.mlflow, "start_run", lambda **kw: calls.append(("start", kw)))
    monkeypatch.setattr(tracking.mlflow, "end_run", lambda **kw: calls.append(("end", kw)))
    monkeypatch.setattr(tracking.mlflow, "log_artifact", lambda path: calls.append(Path(path).name))

    options = {"uri": "http://mlflow:5000"}
    if enabled is not None:
        options["log_system_metrics"] = enabled
    (logger,) = tracking.make_loggers("mlflow", None, "run1", {}, options, resume_run_id="id")
    logger._handle_start(SimpleNamespace())
    logger._handle_end(SimpleNamespace(save_dir=str(tmp_path)))
    logger.close()

    assert calls == [
        "http://mlflow:5000",
        ("start", {"run_id": "id", "log_system_metrics": enabled}),
        "metrics.jsonl",
        "best.pt",
        ("end", {"status": "FINISHED"}),
    ]
