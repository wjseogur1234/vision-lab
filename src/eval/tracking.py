"""평가 Run용 MLflow 3.18.0 실험 기록 모듈 (TASK-08, ADR-0009)."""

import logging
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import torch
from mlflow.entities import LoggedModelInput

from train.tracking import (
    check_server,
    create_external_logged_model,
    ensure_experiment,
    extended_tags,
    log_dataset_input,
    register_logged_model,
)
from utils.tracking_schema import (
    ALLOWED_CHANGE_TARGETS,
    ALLOWED_EXPERIMENT_STATUS,
    format_logged_model_name,
    none_if_empty,
    validate_change_target,
    validate_experiment_status,
)

logger = logging.getLogger(__name__)

REQUIRED_DESCRIPTION_HEADINGS = ("## 목적", "## 가설", "## 변경 사항", "## 비교 기준")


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


def build_evaluation_tags(
    record: dict,
    *,
    experiment_objective: str,
    change_target: str,
    change_method: str,
    baseline_run_id: str | None,
    experiment_status: str = "valid",
    change_scope: str = "single",
    secondary_targets: str | list[str] | tuple[str, ...] | None = None,
    current_best_run_id: str | None = None,
    diff_tags_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """ADR-0009 5.1절 표준 평가 tag와 하위 호환 별칭 tag를 생성한다."""
    validate_change_target(change_target)
    validate_experiment_status(experiment_status)

    dataset = str(record.get("dataset") or "unknown")
    dataset_hash = str(record.get("dataset_hash") or "unknown")
    dataset_source = str(record.get("dataset_source") or "unknown")
    split_hash = str(record.get("split_hash") or "unknown")
    model_family = str(record.get("model") or "unknown")
    git_commit = str(record.get("git_commit") or "unknown")
    git_branch = str(record.get("git_branch") or "unknown")
    git_dirty = str(record.get("git_dirty") or "unknown")

    if record.get("role") == "initial_baseline":
        train_run_id = "none"
    else:
        raw_train_id = record.get("train_mlflow_run_id")
        train_run_id = str(raw_train_id) if raw_train_id else "unknown"

    mandatory_compat = {
        "git_commit": git_commit,
        "git_branch": git_branch,
        "git_dirty": git_dirty,
        "dataset": dataset,
        "dataset_source": dataset_source,
        "dataset_hash": dataset_hash,
        "split_hash": split_hash,
        "model": model_family,
        "purpose": "evaluation",
        "run_id": str(record["id"]),
        "run_dir": str(record["run_dir"]),
    }
    standard = {
        **extended_tags(
            experiment_type="evaluation",
            objective=experiment_objective,
            change_target=change_target,
            change_method=change_method,
            model_role=record.get("role") or "unknown",
            dataset=dataset,
            dataset_hash=dataset_hash,
            baseline_run_id=baseline_run_id,
            experiment_status=experiment_status,
            change_scope=change_scope,
            secondary_targets=secondary_targets,
            current_best_run_id=current_best_run_id,
        ),
        "model.family": model_family,
        "model.id": str(record.get("model_id") or model_family),
        "model.logged_id": none_if_empty(record.get("logged_model_id")),
        "dataset.name": dataset,
        "dataset.source": dataset_source,
        "dataset.split_hash": split_hash,
        "eval.split": str(record.get("split") or "unknown"),
        "train.run_id": train_run_id,
        "mlflow.source.git.commit": git_commit,
        "mlflow.source.git.branch": git_branch,
        "code.git_dirty": git_dirty,
        "local.run_id": str(record["id"]),
        "local.run_dir": str(record["run_dir"]),
    }
    if diff_tags_map:
        standard.update(diff_tags_map)
    return {**mandatory_compat, **standard}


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
        "model.train_run_dir": none_if_empty(record.get("train_run_dir")),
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
        "eval.metadata_build": none_if_empty(metadata_build_hash),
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
    for k in (
        "AP50-95",
        "AP50",
        "AP75",
        "AP_small",
        "AP_medium",
        "AP_large",
        "AR1",
        "AR10",
        "AR100",
        "AR_small",
        "AR_medium",
    ):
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
    """ADR-0009 4A: 경량 요약·차트·diff만 올린다.

    predictions.jsonl, matches.jsonl, per_image.csv, qualitative/*.jpg는 로컬 SoT로 남긴다.
    """
    single_files = (
        "config.yaml",
        "config_diff.json",
        "run.json",
        "metrics.json",
        "latency.json",
        "confusion_matrix.csv",
        "slices.csv",
    )
    for name in single_files:
        path = run_dir / name
        if path.is_file():
            mlflow.log_artifact(str(path))

    curves_dir = run_dir / "curves"
    if curves_dir.is_dir():
        mlflow.log_artifacts(str(curves_dir), artifact_path="curves")

    cases_csv = run_dir / "qualitative" / "cases.csv"
    if cases_csv.is_file():
        mlflow.log_artifact(str(cases_csv), artifact_path="qualitative")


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
    dataset_dir: Path | None = None,
    register_model: bool = False,
) -> str:
    """평가 Run을 MLflow 3.18.0에 기록하고 발급된 MLflow Run ID를 반환한다(ADR-0009)."""
    validated_desc = validate_description(description)
    if tracking_uri.startswith(("http://", "https://")):
        check_server(tracking_uri, timeout=5)

    exp_id = ensure_experiment(tracking_uri, experiment_name)

    final_tags = dict(tags)
    final_tags["mlflow.note.content"] = validated_desc
    if failed:
        final_tags["experiment.status"] = "failed"

    run_name = str(record.get("mlflow_run_name") or record["name"])
    split = str(record["split"])
    status = "FAILED" if failed else "FINISHED"

    with mlflow.start_run(run_name=run_name) as active:
        mlflow_run_id = active.info.run_id
        mlflow.set_tags(final_tags)
        mlflow.log_params(params)

        eval_ds = None
        if dataset_dir is not None:
            context = "validation" if split == "val" else "testing"
            eval_ds = log_dataset_input(
                Path(dataset_dir),
                str(record.get("dataset") or "unknown"),
                split,
                str(record.get("dataset_hash") or "unknown"),
                context=context,
                dataset_source=record.get("dataset_source"),
                split_hash=record.get("split_hash"),
            )

        lm_id = record.get("logged_model_id")
        if not lm_id and not failed:
            suffix = str(record["model_id"]).split(".", 1)[-1] if "." in str(record["model_id"]) else str(record["name"])
            lm_name = format_logged_model_name(str(record.get("model") or "model"), suffix)
            lm_id = create_external_logged_model(
                name=lm_name,
                source_run_id=record.get("train_mlflow_run_id") or mlflow_run_id,
                experiment_id=exp_id,
                params={
                    "model.id": str(record["model_id"]),
                    "model.weights_sha256": str(record.get("weights_sha256") or "unknown"),
                },
                tags={
                    "model.id": str(record["model_id"]),
                    "model.family": str(record.get("model") or "unknown"),
                    "model.role": str(record.get("role") or "unknown"),
                    "model.weights": str(record.get("weights") or "unknown"),
                },
            )
            record["logged_model_id"] = lm_id
            mlflow.set_tag("model.logged_id", lm_id)

        if lm_id:
            mlflow.log_input(model=LoggedModelInput(model_id=str(lm_id)))

        if metrics is not None:
            flat_metrics = flatten_evaluation_metrics(split, metrics, latency)
            if flat_metrics:
                mlflow.log_metrics(
                    flat_metrics,
                    step=0,
                    model_id=str(lm_id) if lm_id else None,
                    dataset=eval_ds,
                )

        if register_model and lm_id and not failed:
            reg_ver = register_logged_model(
                tracking_uri=tracking_uri,
                logged_model_id=str(lm_id),
                role=str(record.get("role") or "candidate"),
                model_family=str(record.get("model") or "unknown"),
                tags={
                    "model.id": str(record["model_id"]),
                    "model.role": str(record.get("role") or "candidate"),
                    "eval.run_id": mlflow_run_id,
                },
            )
            record["registry_version"] = reg_ver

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


__all__ = [
    "ALLOWED_CHANGE_TARGETS",
    "ALLOWED_EXPERIMENT_STATUS",
    "REQUIRED_DESCRIPTION_HEADINGS",
    "build_description",
    "build_evaluation_params",
    "build_evaluation_tags",
    "flatten_evaluation_metrics",
    "log_evaluation_run",
    "mark_run_invalid",
    "validate_description",
]
