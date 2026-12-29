"""평가 Run용 MLflow 3.18.0 실험 기록 모듈 (TASK-08, ADR-0009)."""

import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow.data.meta_dataset import MetaDataset
from mlflow.entities import LoggedModelInput

from tracking import common, layout, run_archive, rundir
from tracking.schema import (
    ALLOWED_CHANGE_TARGETS,
    ALLOWED_EXPERIMENT_STATUS,
    BEST_CONF_KEYS,
    COCO_KEYS,
    DETECTION_KEYS,
    FIXED_KEYS,
    LATENCY_KEYS,
    NEGATIVE_KEYS,
    format_logged_model_name,
    none_if_empty,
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
    mandatory_compat = {
        key: str(record.get(key) or "unknown")
        for key in (
            "git_commit",
            "git_branch",
            "git_dirty",
            "dataset",
            "dataset_source",
            "dataset_hash",
            "split_hash",
            "model",
        )
    }
    mandatory_compat.update(
        purpose="evaluation", run_id=str(record["id"]), run_dir=str(record["run_dir"])
    )
    if record.get("role") == "initial_baseline":
        train_run_id = "none"
    else:
        raw_train_id = record.get("train_mlflow_run_id")
        train_run_id = str(raw_train_id) if raw_train_id else "unknown"

    model_id = str(record.get("model_id") or mandatory_compat["model"])
    standard = {
        **common.extended_tags(
            experiment_type="evaluation",
            objective=experiment_objective,
            change_target=change_target,
            change_method=change_method,
            model_role=record.get("role") or "unknown",
            dataset=mandatory_compat["dataset"],
            dataset_hash=mandatory_compat["dataset_hash"],
            baseline_run_id=baseline_run_id,
            experiment_status=experiment_status,
            change_scope=change_scope,
            secondary_targets=secondary_targets,
            current_best_run_id=current_best_run_id,
        ),
        **common.source_tags(mandatory_compat, model_id=model_id),
        "model.logged_id": none_if_empty(record.get("logged_model_id")),
        "eval.split": str(record.get("split") or "unknown"),
        "train.run_id": train_run_id,
    }
    if record.get("variant"):
        standard["model.variant"] = record["variant"]
    if record.get("experiment_name"):
        standard["experiment.name"] = record["experiment_name"]
        source = record.get("source_model") or {}
        standard.update({
            "task": record.get("task", "detect"), "kind": "eval", "split": record["split"],
            "source_run_id": none_if_empty(source.get("run_id")),
            "source_mlflow_run_id": train_run_id,
            "source_prediction_run_id": none_if_empty(record.get("source_prediction_run_id")),
            "source_checkpoint": none_if_empty(source.get("checkpoint")),
            "source_checkpoint_sha256": none_if_empty(source.get("sha256")),
            **common.dvc_tags(record),
            **common.input_tags(record),
        })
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
        "env.torch": str(record.get("torch_version", "unknown")),
    }


def flatten_evaluation_metrics(
    split: str,
    metrics: dict,
    latency: dict | None = None,
) -> dict[str, float]:
    """mlflow-tracking-spec 7.6절의 eval/<분할>/<지표> 평탄화 맵을 만든다."""
    flat: dict[str, float] = {}

    def add_metrics(prefix: str, values: dict | None, keys: tuple[str, ...]) -> None:
        if not values:
            return
        for key in keys:
            value = values.get(key)
            if value is not None:
                flat[f"eval/{prefix}/{key}"] = float(value)

    add_metrics(split, metrics.get("coco"), COCO_KEYS)
    add_metrics(f"{split}/fixed", metrics.get("fixed"), FIXED_KEYS)
    add_metrics(f"{split}/best", metrics.get("best_conf"), BEST_CONF_KEYS)
    add_metrics(f"{split}/neg", metrics.get("negatives"), NEGATIVE_KEYS)
    add_metrics("latency", latency, LATENCY_KEYS)

    # 출처별 평가는 규격에 지정된 일부 지표만 기록한다.
    for name, subset in (metrics.get("subsets") or {}).items():
        add_metrics(
            name, subset.get("coco"), ("AP50-95", "AP50", "AP75", "AP_small", "AP_medium", "AR100")
        )
        add_metrics(f"{name}/fixed", subset.get("fixed"), DETECTION_KEYS)
        add_metrics(f"{name}/neg", subset.get("negatives"), ("fp_images", "fp"))

    return flat


def _log_eval_artifacts(run_dir: Path) -> None:
    """요약과 지정한 차트만 올린다. 원시 판정과 예측은 로컬에 둔다."""
    single_files = (
        "config.yaml",
        "config_diff.json",
        "run.json",
        "metrics.json",
        "latency.json",
        "slices.csv",
    )
    result = layout.evaluation(run_dir)
    for name in single_files:
        if name in ("config.yaml", "config_diff.json"):
            path = layout.configuration(run_dir) / name
        elif name == "latency.json" and (run_dir / "profiling").is_dir():
            path = run_dir / "profiling" / name
        elif name == "run.json":
            path = layout.metadata(run_dir) / name
        else:
            path = result / name
        if path.is_file():
            mlflow.log_artifact(str(path))

    # 같은 파일이 이전 위치에도 있다면 새 위치를 우선한다.
    artifacts = layout.artifacts(run_dir)
    groups = (
        (None, ("confusion_matrix.csv",), (artifacts, result)),
        ("curves", ("pr.csv", "f1_conf.csv", "iou_sweep.csv"),
         (artifacts / "curves", result / "curves")),
        ("figures", ("confusion_matrix.png", "pr_curve.png", "f1_conf_curve.png", "iou_sweep.png"),
         (artifacts / "figures", result, result / "curves")),
    )
    for destination, names, folders in groups:
        for name in names:
            for folder in folders:
                path = folder / name
                if path.is_file():
                    mlflow.log_artifact(str(path), artifact_path=destination)
                    break
    cases_csv = result / "qualitative" / "cases.csv"
    if cases_csv.is_file():
        mlflow.log_artifact(str(cases_csv), artifact_path="qualitative")


def _log_eval_dataset(dataset_dir: Path, record: dict, split: str) -> MetaDataset:
    """평가에 쓴 분할을 MLflow Dataset 입력으로 기록한다."""
    return common.log_dataset_input(
        Path(dataset_dir),
        str(record.get("dataset") or "unknown"),
        split,
        str(record.get("dataset_hash") or "unknown"),
        context="validation" if split == "val" else "testing",
        dataset_source=record.get("dataset_source"),
        split_hash=record.get("split_hash"),
        identity=record.get("dataset_inputs", {}).get("evaluation"),
    )


def _create_logged_model(record: dict, mlflow_run_id: str, experiment_id: str) -> str:
    """학습 기록에 LoggedModel이 없으면 평가 Run에서 External LoggedModel을 만든다."""
    model_id = str(record["model_id"])
    suffix = model_id.split(".", 1)[-1] if "." in model_id else str(record["name"])
    lm_id = common.create_external_logged_model(
        name=format_logged_model_name(str(record.get("model") or "model"), suffix),
        source_run_id=record.get("train_mlflow_run_id") or mlflow_run_id,
        experiment_id=experiment_id,
        params={
            "model.id": model_id,
            "model.weights_sha256": str(record.get("weights_sha256") or "unknown"),
        },
        tags={
            "model.id": model_id,
            "model.family": str(record.get("model") or "unknown"),
            "model.role": str(record.get("role") or "unknown"),
            "model.weights": str(record.get("weights") or "unknown"),
        },
    )
    record["logged_model_id"] = lm_id
    mlflow.set_tag("model.logged_id", lm_id)
    return lm_id


def _register_model(tracking_uri: str, record: dict, lm_id: str, mlflow_run_id: str) -> str:
    """평가한 모델을 Model Registry에 등록하고 버전을 돌려준다."""
    role = str(record.get("role") or "candidate")
    return common.register_logged_model(
        tracking_uri=tracking_uri,
        logged_model_id=lm_id,
        role=role,
        model_family=str(record.get("model") or "unknown"),
        tags={
            "model.id": str(record["model_id"]),
            "model.role": role,
            "eval.run_id": mlflow_run_id,
            "model.weights": str(record["weights"]),
            "model.weights_sha256": str(
                (record.get("source_model") or {}).get("sha256") or record["weights_sha256"]
            ),
        },
    )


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
        common.check_server(tracking_uri, timeout=5)

    exp_id = common.ensure_experiment(tracking_uri, experiment_name, kind="eval")

    final_tags = dict(tags)
    final_tags["mlflow.note.content"] = validated_desc
    if failed:
        final_tags["experiment.status"] = "failed"

    if record.get("schema_version") == 2:
        record["mlflow_run_name"] = layout.mlflow_run_name(run_dir.name, record["model_id"])
    run_name = str(record.get("mlflow_run_name") or record["name"])
    split = str(record["split"])
    status = "FAILED" if failed else "FINISHED"

    with mlflow.start_run(run_name=run_name) as active:
        mlflow_run_id = active.info.run_id
        if record.get("schema_version") == 2:
            record["mlflow_run_id"] = mlflow_run_id
            record["mlflow_experiment_id"] = exp_id
            rundir.write_record(Path(run_dir), record)
        mlflow.set_tags(final_tags)
        mlflow.log_params(params)

        eval_ds = _log_eval_dataset(dataset_dir, record, split) if dataset_dir is not None else None

        lm_id = record.get("logged_model_id")
        if not lm_id and not failed:
            lm_id = _create_logged_model(record, mlflow_run_id, exp_id)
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
            record["registry_version"] = _register_model(
                tracking_uri, record, str(lm_id), mlflow_run_id
            )

        # 모델 생성·등록 뒤 확정된 ID까지 아티팩트에 포함한다.
        if record.get("schema_version") == 2:
            rundir.write_record(Path(run_dir), record)
        if log_artifacts and not run_archive.managed(Path(run_dir), tracking_uri):
            _log_eval_artifacts(Path(run_dir))
        mlflow.end_run(status=status)

    logger.info("MLflow 평가 Run 기록 완료: %s (status=%s)", mlflow_run_id, status)
    return mlflow_run_id


def record_mlflow(
    tracking_cfg: dict,
    *,
    run_dir: Path,
    record: dict,
    metrics_out: dict | None,
    latency_data: dict | None,
    description: str,
    conf_fixed: float,
    iou_match: float,
    conf_sweep_spec: str,
    iou_sweep_spec: str,
    metadata_build_hash: str | None,
    failed: bool,
    dataset_dir: Path | None = None,
    diff_tags_map: dict[str, str] | None = None,
) -> str:
    """평가 Run의 MLflow tag·param·지표·아티팩트를 기록하고 run.json을 갱신한다."""
    tags = build_evaluation_tags(
        record,
        experiment_objective=str(tracking_cfg["experiment_objective"]),
        change_target=str(tracking_cfg["change_target"]),
        change_method=str(tracking_cfg["change_method"]),
        baseline_run_id=tracking_cfg.get("baseline_run_id"),
        experiment_status="failed" if failed else "valid",
        change_scope=str(tracking_cfg.get("change_scope") or "single"),
        secondary_targets=tracking_cfg.get("change_secondary_targets"),
        current_best_run_id=tracking_cfg.get("current_best_run_id"),
        diff_tags_map=diff_tags_map,
    )
    params = build_evaluation_params(
        record,
        conf_fixed=conf_fixed,
        iou_match=iou_match,
        conf_sweep_spec=conf_sweep_spec,
        iou_sweep_spec=iou_sweep_spec,
        metadata_build_hash=metadata_build_hash,
    )
    mlflow_run_id = log_evaluation_run(
        tracking_uri=str(tracking_cfg["uri"]),
        experiment_name=str(tracking_cfg["experiment"]),
        run_dir=run_dir,
        record=record,
        metrics=metrics_out,
        latency=latency_data,
        description=description,
        tags=tags,
        params=params,
        log_artifacts=False if failed else bool(tracking_cfg.get("log_artifacts", True)),
        failed=failed,
        dataset_dir=dataset_dir,
        register_model=bool(tracking_cfg.get("register_model", False)),
    )
    if record.get("schema_version") != 2:
        record["mlflow_run_id"] = mlflow_run_id
        rundir.write_record(run_dir, record)
    return mlflow_run_id


@contextmanager
def inference_run(run: Path, record: dict, options: dict, *, dataset_dir: Path):
    """독립 추론만 별도 Run을 연다. 평가 내부 추론은 평가의 로그를 공유한다."""
    if record["kind"] != "infer" or options.get("kind", "none") == "none":
        yield
        return
    if options["kind"] != "mlflow":
        raise ValueError(f"지원하지 않는 tracking kind입니다: {options['kind']}")
    uri = options["uri"]
    if uri.startswith(("http://", "https://")):
        common.check_server(uri)
    eid = common.ensure_experiment(uri, record["experiment_name"], kind="infer")
    name = layout.mlflow_run_name(run.name, record["model_id"])
    source = record.get("source_model") or {}
    tags = {
        "local.run_id": record["run_id"], "local.run_dir": record["run_dir"],
        "task": "detect", "kind": "infer", "dataset": record["dataset"],
        "split": record["split"], "model.id": record["model_id"],
        "experiment.name": record["experiment_name"], "experiment.objective": "infer",
        "model.logged_id": none_if_empty(record.get("logged_model_id")),
        "source_run_id": none_if_empty(source.get("run_id")),
        "train.run_id": none_if_empty(record.get("train_mlflow_run_id")),
        "source_checkpoint": none_if_empty(source.get("checkpoint")),
        "source_checkpoint_sha256": none_if_empty(source.get("sha256")),
        **common.dvc_tags(record), **common.input_tags(record),
    }
    with mlflow.start_run(experiment_id=eid, run_name=name, tags=tags) as active:
        record.update(mlflow_run_id=active.info.run_id, mlflow_experiment_id=eid,
                      mlflow_run_name=name)
        mlflow.log_params(record["inference"])
        common.log_dataset_input(
            dataset_dir, record["dataset"], record["split"], record["dataset_hash"],
            context="inference", dataset_source=record["dataset_source"],
            split_hash=record["split_hash"],
            identity=record.get("dataset_inputs", {}).get("evaluation"),
        )
        if record.get("logged_model_id"):
            mlflow.log_input(model=LoggedModelInput(model_id=record["logged_model_id"]))
        yield
        mlflow.set_tag("inference.device", record["inference"]["device"])
        mlflow.log_metrics({
            f"infer/{key}": value for key, value in record["inference_summary"].items()
        })


def log_comparison(
    uri: str, run: Path, record: dict, comparison: dict, *, log_artifacts: bool = True
) -> None:
    """원본 두 실행을 참조하고 변화량만 별도 비교 실행의 지표로 기록한다."""
    exp_id = common.ensure_experiment(uri, record["experiment_name"], kind="compare")
    tags = {
        "task": "detect", "kind": "compare", "split": record["split"],
        "experiment.name": record["experiment_name"], "experiment.objective": "compare",
        "dataset": record["dataset"], "dataset.name": record["dataset"],
        "local.run_id": record["run_id"],
        "local.run_dir": record["run_dir"], "git_commit": record["git_commit"],
        **common.dvc_tags(record),
        **common.input_tags(record),
    }
    client = mlflow.MlflowClient(tracking_uri=uri)
    for side, source in record["source_models"].items():
        source_id = source.get("evaluation_mlflow_run_id")
        if source_id:
            original = client.get_run(source_id)
            if (
                original.info.status != "FINISHED"
                or original.data.tags.get("experiment.status") == "invalid"
                or original.data.tags.get("local.run_id") != source["evaluation_run_id"]
            ):
                raise ValueError(f"MLflow 평가 상태 또는 실행 ID 불일치: {side}")
        for key in ("evaluation_run_id", "evaluation_mlflow_run_id", "model_id", "sha256"):
            tags[f"{side}.{key}"] = none_if_empty(source.get(key))
    title = layout.mlflow_run_name(run.name, tags["run_a.model_id"], tags["run_b.model_id"])
    record["mlflow_run_name"] = title
    with mlflow.start_run(experiment_id=exp_id, run_name=title, tags=tags) as active:
        record["mlflow_experiment_id"] = exp_id
        record["mlflow_run_id"] = active.info.run_id
        mlflow.log_params({**record["comparison"], **record["protocol"]})
        mlflow.log_metrics({
            f"delta/{section}/{metric}": v["delta"]
            for section in ("coco", "fixed", "latency")
            for metric, v in comparison.get(section, {}).items() if v["delta"] is not None
        })
        if log_artifacts and not run_archive.managed(run, uri):
            mlflow.log_artifact(str(run / "metrics.json"))


def mark_run_invalid(tracking_uri: str, mlflow_run_id: str, reason: str) -> None:
    """기존 평가 Run을 invalid로 표시하고 Description 끝에 사유를 덧붙인다(7.8절)."""
    if not reason or not reason.strip():
        raise ValueError("무효 처리 사유를 적어야 합니다.")
    if tracking_uri.startswith(("http://", "https://")):
        common.check_server(tracking_uri, timeout=5)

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
    "record_mlflow",
    "validate_description",
]
