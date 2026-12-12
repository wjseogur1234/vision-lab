"""학습 Run ADR-0009 확장 tag, 실패 상태, MLflow 3.18.0 Dataset/Model 연동 테스트."""

from pathlib import Path
from unittest.mock import Mock

import mlflow

from train import tracking
from utils.file_io import read_json
from utils.tracking_schema import EXPERIMENT_KIND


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
    (logger,) = tracking.make_loggers(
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
    monkeypatch.setattr(tracking.mlflow, "set_tag", lambda k, v: events.append(("tag", k, v)))
    monkeypatch.setattr(tracking.mlflow, "end_run", lambda status: events.append(("end", status)))

    logger = tracking.TaggedMLflowLogger(experiment_name="exp", run_name="run-fail")
    logger._run_active = True
    logger.mark_failed()
    assert logger._run_active is False
    assert events == [("tag", "experiment.status", "failed"), ("end", "FAILED")]

    events.clear()
    logger._run_active = True
    logger.mark_failed("interrupted")
    assert events == [("tag", "experiment.status", "interrupted"), ("end", "KILLED")]


def test_extended_tags_shared_keys_and_empty_baseline():
    tags = tracking.extended_tags(
        experiment_type="evaluation",
        objective="baseline_eval",
        change_target="none",
        change_method="pretrained",
        model_role="initial_baseline",
        dataset="detect-person-all-640",
        dataset_hash="8ed478d6be04",
        baseline_run_id="  ",
    )
    assert tags["dataset.version"] == "detect-person-all-640@8ed478d6be04"
    assert tags["baseline.run_id"] == "none"
    assert tags["current_best.run_id"] == "none"
    assert tags["change.scope"] == "single"
    assert tags["change.secondary_targets"] == "none"
    assert tags["experiment.status"] == "valid"


def test_record_config_diff_saves_same_change_as_tags(tmp_path: Path, monkeypatch):
    load = Mock(return_value=({"inference": {"imgsz": 640}}, "base"))
    monkeypatch.setattr(tracking, "load_baseline_config", load)
    config = {"tracking": {"baseline_run_id": "run-id"}, "inference": {"imgsz": 960}}

    tags = tracking.record_config_diff(config, tmp_path, tmp_path / "run", tracking_uri="local")
    load.assert_called_once_with("local", "run-id", tmp_path)
    document = read_json(tmp_path / "run" / "config_diff.json")
    assert document["baseline_run_name"] == "base"
    assert document["changed"] == [{"key": "inference.imgsz", "baseline": 640, "current": 960}]
    assert tags["diff.count"] == "1"
    assert tags["diff.summary"] == document["summary"]


def test_ensure_experiment_dataset_external_model_and_baseline_config(tmp_path: Path):
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    exp_id = tracking.ensure_experiment(tracking_uri, "person-detection/train")
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment(exp_id)
    assert exp.tags["mlflow.experimentKind"] == EXPERIMENT_KIND

    ds_dir = tmp_path / "data" / "processed" / "detect-person-all-640"
    ds_dir.mkdir(parents=True)
    local_run_dir = tmp_path / "outputs" / "runs" / "detect" / "tr-001"
    local_run_dir.mkdir(parents=True)
    (local_run_dir / "config.yaml").write_text("train:\n  imgsz: 640\n", encoding="utf-8")

    with mlflow.start_run(experiment_id=exp_id, run_name="tr-001__yolo9_p2-s__finetuning-vanilla__all640") as active:
        mlflow.set_tag("local.run_dir", "outputs/runs/detect/tr-001")
        dataset = tracking.log_dataset_input(
            ds_dir,
            "detect-person-all-640",
            "train",
            "8ed478d6be04",
            context="training",
            dataset_source="101,110",
            split_hash="12ea96177138",
        )
        assert dataset.source.uri == ds_dir.resolve().as_uri()
        lm_id = tracking.create_external_logged_model(
            name="yolo9_p2-s__tr-001",
            source_run_id=active.info.run_id,
            experiment_id=exp_id,
            params={"imgsz": "640"},
            tags={"model.role": "candidate"},
        )
        run_id = active.info.run_id

    version = tracking.register_logged_model(
        tracking_uri=tracking_uri,
        logged_model_id=lm_id,
        role="current_best",
        model_family="yolo9_p2-s",
    )
    mv = client.get_model_version_by_alias("person-detector", "champion")
    assert str(mv.version) == version

    base_cfg, base_name = tracking.load_baseline_config(tracking_uri, run_id, tmp_path)
    assert base_cfg == {"train": {"imgsz": 640}}
    assert base_name == "tr-001__yolo9_p2-s__finetuning-vanilla__all640"
