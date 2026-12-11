"""학습 Run 확장 tag 및 실패 상태 기록 테스트 (TASK-08, 09b)."""

from training import tracking


def test_training_extended_tags_when_enabled():
    base_tags = {
        "model": "yolo9_p2-s",
        "dataset": "detect-person-all-640",
        "dataset_hash": "8ed478d6be04",
        "purpose": "baseline",
    }
    options = {
        "uri": "http://mlflow:5000",
        "extended_tags": True,
        "experiment_objective": "small_object_improvement",
        "change_target": "data",
        "change_method": "copy_paste_aug",
        "model_role": "candidate",
        "baseline_run_id": "base-run-123",
        "description": "## 목적\n작은 보행자 개선",
    }
    (logger,) = tracking.make_loggers("mlflow", "person-detection", "run-010", base_tags, options)
    assert logger.tags["experiment.type"] == "training"
    assert logger.tags["experiment.objective"] == "small_object_improvement"
    assert logger.tags["change.target"] == "data"
    assert logger.tags["change.method"] == "copy_paste_aug"
    assert logger.tags["model.role"] == "candidate"
    assert logger.tags["dataset.version"] == "detect-person-all-640@8ed478d6be04"
    assert logger.tags["baseline.run_id"] == "base-run-123"
    assert logger.tags["experiment.status"] == "valid"
    assert logger.tags["mlflow.note.content"] == "## 목적\n작은 보행자 개선"


def test_mark_failed_tags_and_ends_failed_run(monkeypatch):
    events = []
    monkeypatch.setattr(tracking.mlflow, "set_tag", lambda k, v: events.append(("tag", k, v)))
    monkeypatch.setattr(tracking.mlflow, "end_run", lambda status: events.append(("end", status)))

    logger = tracking.TaggedMLflowLogger(experiment_name="exp", run_name="run-fail")
    logger._run_active = True
    logger.mark_failed()

    assert logger._run_active is False
    assert events == [("tag", "experiment.status", "failed"), ("end", "FAILED")]


def test_extended_tags_shared_keys_and_empty_baseline():
    tags = tracking.extended_tags(
        experiment_type="evaluation",
        objective="baseline_comparison",
        change_target="none",
        change_method="pretrained",
        model_role="initial_baseline",
        dataset="detect-person-all-640",
        dataset_hash="8ed478d6be04",
        baseline_run_id="  ",
    )
    assert list(tags) == [
        "experiment.type",
        "experiment.objective",
        "change.target",
        "change.method",
        "model.role",
        "dataset.version",
        "baseline.run_id",
        "experiment.status",
    ]
    assert tags["dataset.version"] == "detect-person-all-640@8ed478d6be04"
    assert tags["baseline.run_id"] == "none"
    assert tags["experiment.status"] == "valid"
