"""평가 Run용 MLflow 실험 기록 모듈 (TASK-08, 09a, mlflow-tracking-spec 7절)."""

import logging
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import torch

from training.tracking import check_server

logger = logging.getLogger(__name__)

REQUIRED_DESCRIPTION_HEADINGS = ("## 목적", "## 가설", "## 변경 사항", "## 비교 기준")
ALLOWED_EXPERIMENT_STATUS = ("valid", "invalid", "failed")
ALLOWED_CHANGE_TARGETS = ("none", "model", "data", "training", "postprocess", "evaluation")


def build_description(
    *,
    objective: str,
    hypothesis: str,
    changes: str,
    baseline_ref: str,
) -> str:
    """mlflow-tracking-spec 7.4절 형식의 Markdown Description을 만든다."""
    sections = [
        ("## 목적", objective.strip()),
        ("## 가설", hypothesis.strip()),
        ("## 변경 사항", changes.strip()),
        ("## 비교 기준", baseline_ref.strip()),
    ]
    for heading, body in sections:
        if not body:
            raise ValueError(f"MLflow Description 항목이 비어 있습니다: {heading}")
    return "\n\n".join(f"{h}\n{b}" for h, b in sections)


def validate_description(description: str | None) -> str:
    if not description or not description.strip():
        raise ValueError("MLflow Description이 비어 있습니다. 평가를 시작하지 않습니다.")
    for heading in REQUIRED_DESCRIPTION_HEADINGS:
        if heading not in description:
            raise ValueError(f"MLflow Description에 필수 제목이 없습니다: {heading}")
    return description.strip()


def _none_if_empty(value: object) -> str:
    if value is None:
        return "none"
    text = str(value).strip()
    return text if text else "none"


def build_evaluation_tags(
    record: dict,
    *,
    experiment_objective: str,
    change_target: str,
    change_method: str,
    baseline_run_id: str | None,
    experiment_status: str = "valid",
) -> dict[str, str]:
    """필수 tag 11개 + 확장 tag 9개를 생성한다(mlflow-tracking-spec 7.2~7.3절)."""
    if change_target not in ALLOWED_CHANGE_TARGETS:
        raise ValueError(f"허용되지 않는 change.target입니다: {change_target}")
    if experiment_status not in ALLOWED_EXPERIMENT_STATUS:
        raise ValueError(f"허용되지 않는 experiment.status입니다: {experiment_status}")

    dataset = str(record.get("dataset") or "unknown")
    dataset_hash = str(record.get("dataset_hash") or "unknown")

    if record.get("role") == "initial_baseline":
        train_run_id = "none"
    else:
        raw_train_id = record.get("train_mlflow_run_id")
        train_run_id = str(raw_train_id) if raw_train_id else "unknown"

    mandatory = {
        "git_commit": str(record.get("git_commit") or "unknown"),
        "git_branch": str(record.get("git_branch") or "unknown"),
        "git_dirty": str(record.get("git_dirty") or "unknown"),
        "dataset": dataset,
        "dataset_source": str(record.get("dataset_source") or "unknown"),
        "dataset_hash": dataset_hash,
        "split_hash": str(record.get("split_hash") or "unknown"),
        "model": str(record.get("model") or "unknown"),
        "purpose": "evaluation",
        "run_id": str(record["id"]),
        "run_dir": str(record["run_dir"]),
    }
    extended = {
        "experiment.type": "evaluation",
        "experiment.objective": str(experiment_objective),
        "change.target": str(change_target),
        "change.method": str(change_method),
        "model.role": str(record.get("role") or "unknown"),
        "dataset.version": f"{dataset}@{dataset_hash}",
        "baseline.run_id": _none_if_empty(baseline_run_id),
        "experiment.status": str(experiment_status),
        "train.run_id": train_run_id,
    }
    return {**mandatory, **extended}


def build_evaluation_params(
    record: dict,
    *,
    conf_fixed: float,
    iou_match: float,
    conf_sweep_spec: str,
    iou_sweep_spec: str,
    metadata_build_hash: str | None = None,
) -> dict[str, str]:
    """mlflow-tracking-spec 7.5절의 평가 파라미터 딕셔너리를 만든다."""
    inf = record.get("inference") or {}
    return {
        "model.id": str(record["model_id"]),
        "model.weights": str(record["weights"]),
        "model.weights_sha256": str(record["weights_sha256"]),
        "model.class_map": str(record.get("class_map", {})),
        "model.train_run_dir": _none_if_empty(record.get("train_run_dir")),
        "eval.split": str(record["split"]),
        "eval.annotation_file": str(record["annotation_file"]),
        "inference.imgsz": str(inf.get("imgsz")),
        "inference.conf": str(inf.get("conf")),
        "inference.iou": str(inf.get("iou")),
        "inference.max_det": str(inf.get("max_det")),
        "inference.batch": str(inf.get("batch")),
        "eval.conf_fixed": str(conf_fixed),
        "eval.iou_match": str(iou_match),
        "eval.conf_sweep": str(conf_sweep_spec),
        "eval.iou_sweep": str(iou_sweep_spec),
        "eval.metadata_build": _none_if_empty(metadata_build_hash),
        "env.device": str(inf.get("device", "unknown")),
        "env.libreyolo": str(record.get("libreyolo_version", "unknown")),
        "env.torch": str(torch.__version__),
    }


def flatten_evaluation_metrics(
    split: str,
    metrics: dict,
    latency: dict | None = None,
) -> dict[str, float]:
    """mlflow-tracking-spec 7.6절의 eval/<분할>/<지표> 평탄화 맵을 만든다."""
    flat: dict[str, float] = {}

    def put(name: str, value: object) -> None:
        if value is not None:
            flat[name] = float(value)

    coco = metrics.get("coco") or {}
    for k in ("AP50-95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR1", "AR10", "AR100", "AR_small", "AR_medium"):
        put(f"eval/{split}/{k}", coco.get(k))

    fixed = metrics.get("fixed") or {}
    for k in ("precision", "recall", "f1", "tp", "fp", "fn", "recall_small", "recall_medium"):
        put(f"eval/{split}/fixed/{k}", fixed.get(k))

    best = metrics.get("best_conf") or {}
    for k in ("conf", "f1", "precision", "recall", "tp", "fp", "fn"):
        put(f"eval/{split}/best/{k}", best.get(k))

    neg = metrics.get("negatives") or {}
    for k in ("images", "fp_images", "fp"):
        put(f"eval/{split}/neg/{k}", neg.get(k))

    if latency:
        for k in ("mean_ms", "p50_ms", "p95_ms"):
            put(f"eval/latency/{k}", latency.get(k))

    subsets = metrics.get("subsets") or {}
    for sub_name, sub_data in subsets.items():
        sub_coco = sub_data.get("coco") or {}
        for k in ("AP50-95", "AP50", "AP75", "AP_small", "AP_medium", "AR100"):
            put(f"eval/{sub_name}/{k}", sub_coco.get(k))
        sub_fixed = sub_data.get("fixed") or {}
        for k in ("precision", "recall", "f1", "tp", "fp", "fn"):
            put(f"eval/{sub_name}/fixed/{k}", sub_fixed.get(k))
        sub_neg = sub_data.get("negatives") or {}
        for k in ("fp_images", "fp"):
            put(f"eval/{sub_name}/neg/{k}", sub_neg.get(k))

    return flat


def _log_eval_artifacts(run_dir: Path) -> None:
    """mlflow-tracking-spec 7.7절: predictions.jsonl, matches.jsonl 제외하고 올린다."""
    single_files = (
        "config.yaml",
        "run.json",
        "metrics.json",
        "latency.json",
        "per_image.csv",
        "confusion_matrix.csv",
        "slices.csv",
    )
    for name in single_files:
        path = run_dir / name
        if path.is_file():
            mlflow.log_artifact(str(path))

    for folder in ("curves", "qualitative"):
        path = run_dir / folder
        if path.is_dir():
            mlflow.log_artifacts(str(path), artifact_path=folder)


def log_evaluation_run(
    *,
    tracking_uri: str,
    experiment_name: str,
    run_dir: Path,
    record: dict,
    metrics: dict | None,
    latency: dict | None,
    description: str,
    tags: dict[str, str],
    params: dict[str, str],
    log_artifacts: bool = True,
    failed: bool = False,
) -> str:
    """평가 Run을 MLflow에 기록하고 발급된 MLflow Run ID를 반환한다."""
    validated_desc = validate_description(description)
    if tracking_uri.startswith(("http://", "https://")):
        check_server(tracking_uri, timeout=5)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    final_tags = dict(tags)
    final_tags["mlflow.note.content"] = validated_desc
    if failed:
        final_tags["experiment.status"] = "failed"

    status = "FAILED" if failed else "FINISHED"
    with mlflow.start_run(run_name=str(record["name"])) as active:
        mlflow_run_id = active.info.run_id
        mlflow.set_tags(final_tags)
        mlflow.log_params(params)
        if metrics is not None:
            flat_metrics = flatten_evaluation_metrics(str(record["split"]), metrics, latency)
            for k, v in flat_metrics.items():
                mlflow.log_metric(k, v, step=0)
        if log_artifacts:
            _log_eval_artifacts(Path(run_dir))
        mlflow.end_run(status=status)
    logger.info("MLflow 평가 Run 기록 완료: %s (status=%s)", mlflow_run_id, status)
    return mlflow_run_id


def mark_run_invalid(tracking_uri: str, mlflow_run_id: str, reason: str) -> None:
    """기존 평가 Run을 invalid로 표시하고 Description 끝에 사유를 덧붙인다(7.8절)."""
    if not reason or not reason.strip():
        raise ValueError("무효 처리 사유를 적어야 합니다.")
    if tracking_uri.startswith(("http://", "https://")):
        check_server(tracking_uri, timeout=5)

    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(mlflow_run_id)
    prev_desc = run.data.tags.get("mlflow.note.content", "")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    new_desc = f"{prev_desc}\n\n## 무효 처리 ({today})\n{reason.strip()}".strip()
    client.set_tag(mlflow_run_id, "experiment.status", "invalid")
    client.set_tag(mlflow_run_id, "mlflow.note.content", new_desc)
