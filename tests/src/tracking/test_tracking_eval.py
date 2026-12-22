"""평가 지표, MLflow 기록과 무효 처리를 검사한다."""

from pathlib import Path

import mlflow

from tracking.eval import (
    build_description,
    build_evaluation_params,
    build_evaluation_tags,
    flatten_evaluation_metrics,
    log_evaluation_run,
    mark_run_invalid,
)


def test_mlflow_evaluation_logging_and_invalid_marking(tmp_path: Path):
    run_dir = tmp_path / "ev-001"
    run_dir.mkdir()
    (run_dir / "metrics.json").write_text("{}", encoding="utf-8")
    (run_dir / "config_diff.json").write_text('{"change_count": 0}\n', encoding="utf-8")
    (run_dir / "per_image.csv").write_text("image_id,tp\n1,1\n", encoding="utf-8")
    (run_dir / "predictions.jsonl").write_text("{}\n", encoding="utf-8")
    (run_dir / "matches.jsonl").write_text("{}\n", encoding="utf-8")
    for folder, filename in (("figures", "pr_curve.png"), ("curves", "pr.csv")):
        directory = run_dir / "artifacts" / folder
        directory.mkdir(parents=True)
        (directory / filename).write_bytes(b"current")
        (directory / "extra.pt").write_bytes(b"excluded")
    (run_dir / "confusion_matrix.csv").write_text("legacy")
    (run_dir / "pr_curve.png").write_bytes(b"legacy")
    qual_dir = run_dir / "qualitative"
    qual_dir.mkdir()
    (qual_dir / "cases.csv").write_text("case_type,image_id\nfn_heavy,1\n", encoding="utf-8")
    (qual_dir / "sample.jpg").write_bytes(b"fake-jpg")

    ds_dir = tmp_path / "data" / "processed" / "full" / "detect-person-all-640"
    ds_dir.mkdir(parents=True)

    record = {
        "id": "eval-uuid-1",
        "name": "ev-001",
        "mlflow_run_name": "ev-001__val__yolo9-s-pre__init__pretrained",
        "run_dir": "outputs/eval/ev-001",
        "model_id": "yolo9-s.pretrained",
        "model": "yolo9-s",
        "role": "initial_baseline",
        "weights": "weights/LibreYOLO9s.pt",
        "weights_sha256": "4ea4a3591c27",
        "class_map": {"0": 1},
        "train_run_dir": None,
        "train_mlflow_run_id": None,
        "logged_model_id": None,
        "dataset": "detect-person-all-640",
        "dataset_source": "101,110",
        "dataset_hash": "8ed478d6be04",
        "split": "val",
        "split_hash": "12ea96177138",
        "annotation_file": "data/processed/full/detect-person-all-640/annotations/val.json",
        "inference": {"imgsz": 640, "conf": 0.001, "iou": 0.6, "max_det": 300, "batch": 16, "device": "cpu"},
        "git_commit": "abc123",
        "git_branch": "feat/training",
        "git_dirty": "false",
        "libreyolo_version": "1.8.0",
        "torch_version": "2.11.0+cu128",
    }
    desc = build_description(
        objective="기준 평가",
        hypothesis="없음",
        changes="없음",
        baseline_ref="없음",
    )
    tags = build_evaluation_tags(
        record,
        experiment_objective="baseline_eval",
        change_target="none",
        change_method="pretrained",
        baseline_run_id=None,
    )
    assert tags["experiment.type"] == "evaluation"
    assert tags["baseline.run_id"] == "none"
    assert tags["train.run_id"] == "none"
    assert tags["dataset.version"] == "detect-person-all-640@8ed478d6be04"
    assert tags["mlflow.source.git.commit"] == "abc123"

    params = build_evaluation_params(
        record, conf_fixed=0.25, iou_match=0.50, conf_sweep_spec="0.10:0.90:0.05", iou_sweep_spec="0.50:0.95:0.05"
    )
    # 실행 환경은 평가 프로세스가 아니라 추론 기록의 값이다.
    assert params["env.device"] == "cpu"
    assert params["env.libreyolo"] == "1.8.0"
    assert params["env.torch"] == "2.11.0+cu128"
    older = {key: value for key, value in record.items() if key != "torch_version"}
    older_params = build_evaluation_params(
        older, conf_fixed=0.25, iou_match=0.50, conf_sweep_spec="0.10:0.90:0.05", iou_sweep_spec="0.50:0.95:0.05"
    )
    assert older_params["env.torch"] == "unknown"
    metrics = {
        "coco": {"AP50-95": 0.30, "AP50": 0.55},
        "fixed": {"precision": 0.7, "recall": 0.6, "f1": 0.646, "tp": 60, "fp": 25, "fn": 40},
        "best_conf": {"conf": 0.30, "f1": 0.66, "precision": 0.72, "recall": 0.61},
        "negatives": {"images": 10, "fp_images": 2, "fp": 3},
    }
    flat = flatten_evaluation_metrics("val", metrics, {"mean_ms": 5.0, "p95_ms": 7.0})
    assert flat["eval/val/AP50-95"] == 0.30
    assert flat["eval/latency/p95_ms"] == 7.0

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    run_id = log_evaluation_run(
        tracking_uri=tracking_uri,
        experiment_name="person-detection/eval",
        run_dir=run_dir,
        record=record,
        metrics=metrics,
        latency={"mean_ms": 5.0, "p95_ms": 7.0},
        description=desc,
        tags=tags,
        params=params,
        log_artifacts=True,
        dataset_dir=ds_dir,
        register_model=True,
    )
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("person-detection/eval")
    assert exp.tags["mlflow.experimentKind"] == "custom_model_development"

    logged = client.get_run(run_id)
    assert logged.info.run_name == "ev-001__val__yolo9-s-pre__init__pretrained"
    assert logged.data.tags["experiment.status"] == "valid"
    assert logged.data.metrics["eval/val/AP50-95"] == 0.30

    # 5A Dataset 네이티브 입력 확인
    assert len(logged.inputs.dataset_inputs) == 1
    assert logged.inputs.dataset_inputs[0].dataset.name == "detect-person-all-640:val"

    # 6A External LoggedModel + Model Registry Alias 확인
    lm_id = record["logged_model_id"]
    assert lm_id and lm_id.startswith("m-")
    assert len(logged.inputs.model_inputs) == 1
    assert logged.inputs.model_inputs[0].model_id == lm_id
    lm = mlflow.get_logged_model(lm_id)
    assert any(m.key == "eval/val/AP50-95" and m.dataset_name == "detect-person-all-640:val" for m in lm.metrics)
    mv = client.get_model_version_by_alias("person-detector", "baseline-yolo9s")
    assert str(mv.version) == record["registry_version"]

    # 4A 경량 아티팩트 확인 (per_image.csv, sample.jpg, predictions/matches 제외)
    artifacts = {a.path for a in client.list_artifacts(run_id)}
    assert "metrics.json" in artifacts
    assert "config_diff.json" in artifacts
    assert "confusion_matrix.csv" in artifacts
    assert "artifacts" not in artifacts and "pr_curve.png" not in artifacts
    for path in ("figures/pr_curve.png", "curves/pr.csv"):
        folder = path.split("/")[0]
        assert [a.path for a in client.list_artifacts(run_id, path=folder)] == [path]
        assert Path(client.download_artifacts(run_id, path)).read_bytes() == b"current"
    assert "per_image.csv" not in artifacts
    assert "predictions.jsonl" not in artifacts
    assert "matches.jsonl" not in artifacts
    qual_artifacts = {a.path for a in client.list_artifacts(run_id, path="qualitative")}
    assert qual_artifacts == {"qualitative/cases.csv"}

    mark_run_invalid(tracking_uri, run_id, "테스트 무효화")
    updated = client.get_run(run_id)
    assert updated.data.tags["experiment.status"] == "invalid"
    assert "테스트 무효화" in updated.data.tags["mlflow.note.content"]
