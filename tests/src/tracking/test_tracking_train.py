"""학습 시작, 재개, 실패 시 LibreYOLO 로거의 동작을 검사한다."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tracking import rundir
from tracking import train as train_tracking


def test_make_loggers_handles_none_mlflow_and_unknown():
    assert train_tracking.make_loggers("none", None, "run1", {}, {}) == []

    loggers = train_tracking.make_loggers(
        kind="mlflow",
        experiment="person-detection",
        run_name="run-001",
        tags={"model": "yolox-s", "git_dirty": "false"},
        options={"uri": "http://mlflow:5000", "log_artifacts": True, "log_checkpoints": False},
    )
    assert len(loggers) == 1
    logger = loggers[0]
    assert isinstance(logger, train_tracking.TaggedMLflowLogger)
    assert logger.tracking_uri == "http://mlflow:5000"
    assert logger.experiment_name == "person-detection"
    assert logger.run_name == "run-001"
    assert logger.log_checkpoints is False
    assert logger.tags == {"model": "yolox-s", "git_dirty": "false"}

    with pytest.raises(ValueError, match="tracking kind"):
        train_tracking.make_loggers("wandb", "exp", "run1", {}, {})


@pytest.mark.parametrize(
    ("enabled", "inherited", "expected"),
    [(True, "false", "true"), (False, "true", "false"), (None, "true", "true")],
)
def test_new_run_scopes_system_metrics_to_libreyolo_start(monkeypatch, enabled, inherited, expected):
    key = "MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING"
    monkeypatch.setenv(key, inherited)
    options = {} if enabled is None else {"log_system_metrics": enabled}
    (logger,) = train_tracking.make_loggers("mlflow", None, "smoke", {}, options)

    def start_run(**kwargs):
        assert os.environ[key] == expected
        raise RuntimeError("offline")

    monkeypatch.setattr(train_tracking.mlflow, "start_run", start_run)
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

    monkeypatch.setattr(train_tracking.MLflowLogger, "_handle_start", fake_super_start)
    monkeypatch.setattr(train_tracking.MLflowLogger, "_handle_end", fake_super_end)
    monkeypatch.setattr(
        train_tracking.mlflow, "active_run", lambda: SimpleNamespace(info=SimpleNamespace(run_id="id"))
    )
    monkeypatch.setattr(train_tracking.mlflow, "set_tags", lambda tags: events.append(("set_tags", tags)))
    monkeypatch.setattr(
        train_tracking.mlflow, "log_artifact", lambda path: events.append(("log_artifact", path))
    )

    monkeypatch.setattr(train_tracking.mlflow, "log_dict", lambda cfg, path: events.append((path, cfg)))
    logger = train_tracking.TaggedMLflowLogger(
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


@pytest.mark.parametrize("enabled", [True, False, None])
@pytest.mark.parametrize("checkpoint", [True, False, None])
def test_resume_logger_reuses_run_without_relogging_initial_artifacts(
    tmp_path, monkeypatch, enabled, checkpoint
):
    (tmp_path / "train_config.yaml").touch()
    (tmp_path / "metrics.jsonl").touch()
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "best.pt").touch()
    calls = []

    def initial_only(*args, **kwargs):
        pytest.fail("재개에서 최초 실행 정보를 기록했다.")

    for method in ["log_params", "set_tags", "log_dict", "set_experiment"]:
        monkeypatch.setattr(train_tracking.mlflow, method, initial_only)
    monkeypatch.setattr(train_tracking.mlflow, "set_tracking_uri", lambda uri: calls.append(uri))
    monkeypatch.setattr(train_tracking.mlflow, "start_run", lambda **kw: calls.append(("start", kw)))
    monkeypatch.setattr(train_tracking.mlflow, "end_run", lambda **kw: calls.append(("end", kw)))
    monkeypatch.setattr(
        train_tracking.mlflow, "log_artifact",
        lambda path, artifact_path=None: calls.append((artifact_path, Path(path).name)),
    )

    options = {"uri": "http://mlflow:5000"}
    if checkpoint is not None:
        options["log_checkpoints"] = checkpoint
    if enabled is not None:
        options["log_system_metrics"] = enabled
    (logger,) = train_tracking.make_loggers("mlflow", None, "run1", {}, options, resume_run_id="id")
    logger._handle_start(SimpleNamespace())
    logger._handle_end(SimpleNamespace(save_dir=str(tmp_path)))
    logger.close()

    assert calls == [
        "http://mlflow:5000",
        ("start", {"run_id": "id", "log_system_metrics": enabled}),
        (None, "metrics.jsonl"),
        *([("checkpoints", "best.pt")] if checkpoint else []),
        ("end", {"status": "FINISHED"}),
    ]


def test_extended_resume_tags_only_the_reopened_run(monkeypatch):
    calls = []
    monkeypatch.setattr(train_tracking.mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(train_tracking.mlflow, "start_run", lambda **kw: calls.append("start"))
    monkeypatch.setattr(train_tracking.mlflow, "set_tags", lambda tags: calls.append(tags))

    (logger,) = train_tracking.make_loggers(
        "mlflow",
        None,
        "run1",
        {"git_commit": "new-commit"},
        {"uri": "http://mlflow:5000"},
        resume_run_id="id",
        resume_tags={"resume.1.train.epochs": "50→100"},
    )
    logger._handle_start(SimpleNamespace())

    # 최초 Run의 출처 tag(git_commit)는 다시 쓰지 않는다.
    assert calls == ["start", {"resume.1.train.epochs": "50→100"}]


def test_new_run_uses_same_model_id_for_tags_and_registration(tmp_path):
    run_dir = tmp_path / "2026-12-20_17-27_seed0"
    run_dir.mkdir()
    record = {
        "run_id": "063b4606-d92a-4aeb-afb1-95635f4cb1fc",
        "run_name": run_dir.name,
        "run_dir": run_dir.name,
    }
    tags = {
        "model": "yolo9-s",
        "dataset": "mini",
        "dataset_source": "101",
        "dataset_hash": "abc",
        "split_hash": "def",
    }
    config = {"tracking": {"kind": "mlflow", "extended_tags": True}, "train": {"epochs": 50}}
    (logger,) = train_tracking.make_run_loggers(
        config,
        run_dir=run_dir,
        repo_dir=tmp_path,
        dataset_dir=tmp_path / "mini",
        record=record,
        tags=tags,
        resuming=False,
    )
    assert logger.tags["model.id"] == logger.model_info["tags"]["model.id"] == "yolo9-s.063b4606.best"
    assert logger.model_info["params"]["epochs"] == "50"
    assert logger.dataset_info["dataset_name"] == "mini"
    assert (run_dir / "config_diff.json").is_file()
    logger.on_run_start("mlflow-id")
    logger.on_model_logged("model-id", "2")
    saved = rundir.read_record(run_dir)
    assert saved["mlflow_run_id"] == "mlflow-id"
    assert saved["logged_model_id"] == "model-id"
    assert saved["registry_version"] == "2"


def test_training_extended_tags_when_enabled():
    base_tags = {
        "model": "yolo9_p2-s",
        "dataset": "detect-person-all-640",
        "dataset_hash": "8ed478d6be04",
        "dataset_source": "101,110",
        "split_hash": "12ea96177138",
        "git_commit": "abc123",
        "git_branch": "feat/training",
        "git_dirty": "false",
        "purpose": "baseline",
        "run_id": "uuid-1",
        "run_dir": "outputs/runs/detect/tr-008",
    }
    options = {
        "uri": "http://mlflow:5000",
        "extended_tags": True,
        "experiment_objective": "improvement",
        "change_target": "augmentation",
        "change_method": "copy_paste_aug",
        "change_scope": "multi",
        "change_secondary_targets": "preprocessing",
        "model_role": "candidate",
        "baseline_run_id": "base-run-123",
        "current_best_run_id": "best-run-456",
        "description": "## 목적\n작은 보행자 개선",
    }
    (logger,) = train_tracking.make_loggers(
        "mlflow",
        "person-detection/train",
        "tr-008__yolo9_p2-s__augmentation-copy_paste_aug__all640",
        base_tags,
        options,
        diff_tags_map={"diff.has_changes": "true", "diff.count": "1", "diff.summary": "train.imgsz:640->960"},
        source_run_id="src-run-789",
        model_id="yolo9_p2-s.tr-008.best",
    )
    assert logger.set_experiment_kind is True
    assert logger.tags["experiment.type"] == "training"
    assert logger.tags["experiment.objective"] == "improvement"
    assert logger.tags["change.target"] == "augmentation"
    assert logger.tags["change.method"] == "copy_paste_aug"
    assert logger.tags["change.scope"] == "multi"
    assert logger.tags["change.secondary_targets"] == "preprocessing"
    assert logger.tags["model.family"] == "yolo9_p2-s"
    assert logger.tags["model.id"] == "yolo9_p2-s.tr-008.best"
    assert logger.tags["model.role"] == "candidate"
    assert logger.tags["dataset.version"] == "detect-person-all-640@8ed478d6be04"
    assert logger.tags["baseline.run_id"] == "base-run-123"
    assert logger.tags["current_best.run_id"] == "best-run-456"
    assert logger.tags["source.run_id"] == "src-run-789"
    assert logger.tags["experiment.status"] == "valid"
    assert logger.tags["mlflow.source.git.commit"] == "abc123"
    assert logger.tags["diff.has_changes"] == "true"
    assert logger.tags["mlflow.note.content"] == "## 목적\n작은 보행자 개선"


def test_mark_failed_tags_and_ends_failed_or_interrupted_run(monkeypatch):
    events = []
    monkeypatch.setattr(train_tracking.mlflow, "set_tag", lambda k, v: events.append(("tag", k, v)))
    monkeypatch.setattr(train_tracking.mlflow, "end_run", lambda status: events.append(("end", status)))

    logger = train_tracking.TaggedMLflowLogger(experiment_name="exp", run_name="run-fail")
    logger._run_active = True
    logger.mark_failed()
    assert logger._run_active is False
    assert events == [("tag", "experiment.status", "failed"), ("end", "FAILED")]

    events.clear()
    logger._run_active = True
    logger.mark_failed("interrupted")
    assert events == [("tag", "experiment.status", "interrupted"), ("end", "KILLED")]


def test_final_upload_only_includes_record_and_training_plots(tmp_path, monkeypatch):
    figures = tmp_path / "artifacts/figures"
    figures.mkdir(parents=True)
    for name in ("loss_curve.png", "val_ap_curve.png", "other.pt"):
        (figures / name).touch()
    (tmp_path / "run.json").touch()
    calls = []

    def upload(run_id, path, artifact_path=None):
        calls.append((run_id, artifact_path, Path(path).name))

    client = SimpleNamespace(log_artifact=upload)
    monkeypatch.setattr(train_tracking.mlflow, "MlflowClient", lambda **kwargs: client)
    logger = train_tracking.TaggedMLflowLogger(log_artifacts=False)
    logger.upload_final_artifacts("existing", tmp_path)
    assert not calls
    logger = train_tracking.TaggedMLflowLogger()
    assert logger.log_checkpoints is False
    logger.upload_final_artifacts("existing", tmp_path)
    assert calls == [
        ("existing", None, "run.json"),
        ("existing", "figures", "loss_curve.png"),
        ("existing", "figures", "val_ap_curve.png"),
    ]
