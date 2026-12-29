"""학습과 평가가 공유하는 MLflow 서버, 실행, 데이터셋과 모델 등록을 관리한다."""

import json
import logging
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import mlflow
from mlflow.data import dataset_source_registry
from mlflow.data.meta_dataset import MetaDataset

from tracking.config_diff import compute_config_diff, diff_tags, write_config_diff
from tracking.layout import configuration, experiment_tags
from tracking.schema import (
    EXPERIMENT_KIND,
    REGISTERED_MODEL_NAME,
    none_if_empty,
    registry_alias_for_role,
    validate_change_scope,
    validate_change_target,
    validate_experiment_status,
    validate_secondary_targets,
)
from utils.dataset_paths import recorded_path
from utils.file_io import read_yaml

logger = logging.getLogger(__name__)


def check_server(uri: str, timeout: int = 5) -> None:
    try:
        with urlopen(f"{uri.rstrip('/')}/health", timeout=timeout) as response:
            if response.status != 200:
                raise ConnectionError(f"MLflow 상태 확인 응답: HTTP {response.status}")
    except (URLError, TimeoutError, ValueError) as error:
        raise ConnectionError(f"MLflow 서버 상태를 확인할 수 없습니다: {error}") from error


@contextmanager
def temporary_env(options: dict[str, str]) -> Iterator[None]:
    previous = {name: os.environ.get(name) for name in options}
    try:
        os.environ.update(options)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def check_run(uri: str, run_id: str, timeout: int = 5) -> None:
    check_server(uri, timeout=timeout)
    options = {
        "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "0",
        "MLFLOW_HTTP_REQUEST_TIMEOUT": str(timeout),
    }
    with temporary_env(options):
        run = mlflow.MlflowClient(tracking_uri=uri).get_run(run_id)
        if run.info.lifecycle_stage == "deleted":
            raise ValueError(f"삭제된 MLflow Run입니다: {run_id}")


def dvc_tags(record: dict) -> dict[str, str]:
    data = record.get("dataset_info") or record.get("dataset")
    ref = data.get("dvc", {}) if isinstance(data, dict) else {}
    tags = {
        f"dvc.{name}": str(value)
        for name, value in ref.items() if value is not None and not isinstance(value, dict)
    } | ({"dvc.images": ref["images"]["content_hash"]}
         if (ref.get("images") or {}).get("content_hash") else {})
    if isinstance(data, dict) and data.get("path"):
        tags["dataset.path"] = data["path"]
        if ref.get("metadata_path"):
            tags["dataset.dvc_path"] = ref["metadata_path"]
        if record.get("annotation_file"):
            tags["dataset.annotation_file"] = record["annotation_file"]
    return tags


def ensure_experiment(tracking_uri: str | None, experiment_name: str, *, kind: str | None = None) -> str:
    """MLflow의 공식 실험 유형과 프로젝트의 작업 종류를 분리한다."""
    tags = {"mlflow.experimentKind": EXPERIMENT_KIND}
    if kind is not None:
        if kind not in {"train", "infer", "eval", "compare"}:
            raise ValueError(f"알 수 없는 실험 종류: {kind}")
        tags["kind"] = kind
        tags.update(experiment_tags(experiment_name, kind))
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    existing = client.get_experiment_by_name(experiment_name)
    if existing is None:
        try:
            exp_id = client.create_experiment(
                experiment_name,
                tags=tags,
            )
        except mlflow.exceptions.MlflowException as error:
            # 다른 모델의 동시 실행이 같은 연구 그룹을 먼저 만들었을 수 있다.
            if error.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
            existing = client.get_experiment_by_name(experiment_name)
            if existing is None:
                raise
    if existing is not None:
        exp_id = existing.experiment_id
        if kind and existing.tags.get("kind") not in (None, kind):
            raise ValueError(f"기존 실험 종류와 다릅니다: {experiment_name}")
        for key, value in tags.items():
            if key.startswith("dataset.") and existing.tags.get(key) not in (None, value):
                raise ValueError(f"기존 실험의 데이터셋 태그가 다릅니다: {experiment_name} / {key}")
        for key, value in tags.items():
            if existing.tags.get(key) != value:
                client.set_experiment_tag(exp_id, key, value)
    mlflow.set_experiment(experiment_name)
    return str(exp_id)


def build_meta_dataset(
    dataset_dir: Path,
    dataset_name: str,
    split: str,
    dataset_hash: str,
) -> MetaDataset:
    """파일 복사 없이 MLflow 3 Dataset 메타데이터 객체를 만든다(ADR-0009 5A)."""
    uri = recorded_path(dataset_dir, Path.cwd()).resolve().as_uri()
    source = dataset_source_registry.get_dataset_source_from_json(
        json.dumps({"uri": uri}), source_type="local"
    )
    digest = (str(dataset_hash or "unknown").strip() or "unknown")[:8]
    return MetaDataset(
        source=source,
        name=f"{dataset_name}:{split}",
        digest=digest,
    )


def input_tags(record: dict) -> dict[str, str]:
    """분할과 사용 목적을 구분해 신규 Run에만 기록한다."""
    prefixes = {"train": "train_data", "validation": "validation_data", "evaluation": "eval_data"}
    return {
        f"{prefixes[role]}.{key}": str(value)
        for role, item in record.get("dataset_inputs", {}).items()
        for key, value in item.items() if value is not None
    }


def log_dataset_input(
    dataset_dir: Path,
    dataset_name: str,
    split: str,
    dataset_hash: str,
    *,
    context: str,
    dataset_source: str | None = None,
    split_hash: str | None = None,
    identity: dict | None = None,
) -> MetaDataset:
    """현재 활성 MLflow Run에 Dataset 입력을 기록하고 MetaDataset을 반환한다."""
    ds = build_meta_dataset(dataset_dir, dataset_name, split, dataset_hash)
    tags = {
        "dataset.source": none_if_empty(dataset_source),
        "dataset.split_hash": none_if_empty(split_hash),
        "dataset.version": f"{dataset_name}@{dataset_hash}",
        **{f"dataset.{k}": str(v) for k, v in (identity or {}).items() if v is not None},
    }
    mlflow.log_input(dataset=ds, context=context, tags=tags)
    return ds


def load_baseline_config(
    tracking_uri: str | None,
    baseline_run_id: str | None,
    repo_dir: Path,
) -> tuple[dict | None, str | None]:
    """비교 기준 Run의 config.yaml과 Run 이름을 로컬→MLflow 순으로 읽는다."""
    if not baseline_run_id or str(baseline_run_id).strip() in {"", "none"}:
        return None, None
    run_id = str(baseline_run_id).strip()
    try:
        client = mlflow.MlflowClient(tracking_uri=tracking_uri)
        run = client.get_run(run_id)
    except (mlflow.exceptions.MlflowException, OSError, ValueError, RuntimeError) as error:
        logger.warning("기준 Run(%s) 조회 실패: %s", run_id, error)
        return None, None

    run_name = run.info.run_name or run_id
    local_dir = run.data.tags.get("local.run_dir") or run.data.tags.get("run_dir")
    if local_dir:
        local_cfg = configuration(Path(repo_dir) / local_dir) / "config.yaml"
        if local_cfg.is_file():
            loaded = read_yaml(local_cfg)
            if isinstance(loaded, dict):
                return loaded, run_name

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            paths = {item.path for item in client.list_artifacts(run_id)}
            name = ".hydra/config.yaml" if ".hydra" in paths else "config.yaml"
            downloaded = Path(client.download_artifacts(run_id, name, tmp_dir))
            if downloaded.is_file():
                loaded = read_yaml(downloaded)
                if isinstance(loaded, dict):
                    return loaded, run_name
    except (mlflow.exceptions.MlflowException, OSError, ValueError, RuntimeError) as error:
        logger.warning("기준 Run(%s) config.yaml 아티팩트 조회 실패: %s", run_id, error)
    return None, run_name


def record_config_diff(
    config: dict, repo_dir: Path, run_dir: Path, *, tracking_uri: str | None
) -> dict[str, str]:
    """학습과 평가에서 기준 설정과의 차이를 저장하고 MLflow 태그를 반환한다."""
    baseline_run_id = config["tracking"].get("baseline_run_id")
    base_cfg, base_name = load_baseline_config(tracking_uri, baseline_run_id, repo_dir)
    run_id = str(baseline_run_id or "")
    document = compute_config_diff(
        base_cfg,
        config,
        baseline_run_id=None if run_id in {"", "none"} else run_id,
        baseline_run_name=base_name,
    )
    write_config_diff(configuration(run_dir) / "config_diff.json", document)
    return diff_tags(document)


def create_external_logged_model(
    *,
    name: str,
    source_run_id: str | None,
    experiment_id: str,
    params: dict[str, str] | None = None,
    tags: dict[str, str] | None = None,
) -> str:
    """가중치 복사 없이 MLflow 3 External LoggedModel을 생성한다(ADR-0009 6A)."""
    logged_model = mlflow.create_external_model(
        name=name,
        source_run_id=source_run_id,
        model_type="object-detection",
        params={k: str(v) for k, v in (params or {}).items()},
        tags={k: str(v) for k, v in (tags or {}).items()},
        experiment_id=experiment_id,
    )
    return str(logged_model.model_id)


def register_logged_model(
    *,
    tracking_uri: str | None,
    logged_model_id: str,
    role: str,
    model_family: str,
    tags: dict[str, str] | None = None,
    registered_name: str = REGISTERED_MODEL_NAME,
) -> str:
    """LoggedModel을 Model Registry에 버전 등록하고 역할별 표준 Alias를 부여한다."""
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mv = mlflow.register_model(f"models:/{logged_model_id}", registered_name, tags=tags)
    alias = registry_alias_for_role(role, model_family)
    if alias:
        client = mlflow.MlflowClient(tracking_uri=tracking_uri)
        client.set_registered_model_alias(registered_name, alias, str(mv.version))
    return str(mv.version)


def source_tags(base: dict, *, model_id: str | None = None) -> dict[str, str]:
    """학습·평가에서 모델, 데이터, 코드와 로컬 실행의 출처를 같은 태그로 기록한다."""

    def value(key: str) -> str:
        return str(base.get(key) or "unknown")

    family = value("model")
    return {
        "model.family": family,
        "model.id": model_id or family,
        "dataset.name": value("dataset"),
        "dataset.source": value("dataset_source"),
        "dataset.split_hash": value("split_hash"),
        "mlflow.source.git.commit": value("git_commit"),
        "mlflow.source.git.branch": value("git_branch"),
        "code.git_dirty": value("git_dirty"),
        "local.run_id": value("run_id"),
        "local.run_dir": value("run_dir"),
    }


def extended_tags(
    *,
    experiment_type: str,
    objective: object,
    change_target: object,
    change_method: object,
    model_role: object,
    dataset: str,
    dataset_hash: str,
    baseline_run_id: object,
    experiment_status: str = "valid",
    change_scope: str = "single",
    secondary_targets: str | list[str] | tuple[str, ...] | None = None,
    current_best_run_id: object = None,
) -> dict[str, str]:
    """학습·평가 Run 공통 분류·계보 tag(ADR-0009 5.1절)."""
    target = validate_change_target(str(change_target))
    status = validate_experiment_status(str(experiment_status))
    scope = validate_change_scope(str(change_scope))
    secondary = validate_secondary_targets(secondary_targets)
    return {
        "experiment.type": experiment_type,
        "experiment.objective": str(objective),
        "change.target": target,
        "change.method": str(change_method),
        "change.scope": scope,
        "change.secondary_targets": secondary,
        "model.role": str(model_role),
        "dataset.version": f"{dataset}@{dataset_hash}",
        "baseline.run_id": none_if_empty(baseline_run_id),
        "current_best.run_id": none_if_empty(current_best_run_id),
        "experiment.status": status,
    }
