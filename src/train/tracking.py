import json
import logging
import os
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import mlflow
from libreyolo.training import MLflowLogger
from mlflow.data import dataset_source_registry
from mlflow.data.meta_dataset import MetaDataset

from utils.config_diff import compute_config_diff, diff_tags, write_config_diff
from utils.file_io import read_yaml
from utils.tracking_schema import (
    EXPERIMENT_KIND,
    REGISTERED_MODEL_NAME,
    none_if_empty,
    registry_alias_for_role,
    validate_change_scope,
    validate_change_target,
    validate_experiment_status,
    validate_secondary_targets,
)

logger = logging.getLogger(__name__)


def check_server(uri: str, timeout: int = 5) -> None:
    try:
        with urlopen(f"{uri.rstrip('/')}/health", timeout=timeout) as response:
            if response.status != 200:
                raise ConnectionError(f"MLflow 상태 확인 응답: HTTP {response.status}")
    except (URLError, TimeoutError, ValueError) as error:
        raise ConnectionError(f"MLflow 서버 상태를 확인할 수 없습니다: {error}") from error


@contextmanager
def _temporary_env(options: dict[str, str]) -> Iterator[None]:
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
    with _temporary_env(options):
        run = mlflow.MlflowClient(tracking_uri=uri).get_run(run_id)
        if run.info.lifecycle_stage == "deleted":
            raise ValueError(f"삭제된 MLflow Run입니다: {run_id}")


def ensure_experiment(tracking_uri: str | None, experiment_name: str) -> str:
    """Experiment를 확보하고 MLflow 3 공식 태그(`mlflow.experimentKind`)를 설정한다."""
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    existing = client.get_experiment_by_name(experiment_name)
    if existing is None:
        exp_id = client.create_experiment(
            experiment_name,
            tags={"mlflow.experimentKind": EXPERIMENT_KIND},
        )
    else:
        exp_id = existing.experiment_id
        if existing.tags.get("mlflow.experimentKind") != EXPERIMENT_KIND:
            client.set_experiment_tag(exp_id, "mlflow.experimentKind", EXPERIMENT_KIND)
    mlflow.set_experiment(experiment_name)
    return str(exp_id)


def build_meta_dataset(
    dataset_dir: Path,
    dataset_name: str,
    split: str,
    dataset_hash: str,
) -> MetaDataset:
    """파일 복사 없이 MLflow 3 Dataset 메타데이터 객체를 만든다(ADR-0009 5A)."""
    source = dataset_source_registry.get_dataset_source_from_json(
        json.dumps({"uri": Path(dataset_dir).resolve().as_uri()}), source_type="local"
    )
    digest = (str(dataset_hash or "unknown").strip() or "unknown")[:8]
    return MetaDataset(
        source=source,
        name=f"{dataset_name}:{split}",
        digest=digest,
    )


def log_dataset_input(
    dataset_dir: Path,
    dataset_name: str,
    split: str,
    dataset_hash: str,
    *,
    context: str,
    dataset_source: str | None = None,
    split_hash: str | None = None,
) -> MetaDataset:
    """현재 활성 MLflow Run에 Dataset 입력을 기록하고 MetaDataset을 반환한다."""
    ds = build_meta_dataset(dataset_dir, dataset_name, split, dataset_hash)
    tags = {
        "dataset.source": none_if_empty(dataset_source),
        "dataset.split_hash": none_if_empty(split_hash),
        "dataset.version": f"{dataset_name}@{dataset_hash}",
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
        local_cfg = Path(repo_dir) / local_dir / "config.yaml"
        if local_cfg.is_file():
            loaded = read_yaml(local_cfg)
            if isinstance(loaded, dict):
                return loaded, run_name

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            downloaded = Path(client.download_artifacts(run_id, "config.yaml", tmp_dir))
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
    write_config_diff(run_dir / "config_diff.json", document)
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


class TaggedMLflowLogger(MLflowLogger):
    def __init__(
        self,
        *,
        tracking_uri: str | None = None,
        experiment_name: str | None = None,
        run_name: str | None = None,
        log_artifacts: bool = True,
        log_checkpoints: bool = True,
        log_system_metrics: bool | None = None,
        tags: dict[str, str] | None = None,
        config: dict | None = None,
        on_run_start: Callable[[str], None] | None = None,
        resume_run_id: str | None = None,
        set_experiment_kind: bool = False,
        dataset_info: dict | None = None,
        model_info: dict | None = None,
        on_model_logged: Callable[[str, str | None], None] | None = None,
    ):
        super().__init__(
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
            run_name=run_name,
            log_artifacts=log_artifacts,
            log_checkpoints=log_checkpoints,
        )
        self.log_system_metrics = log_system_metrics
        self.tags = {key: str(value) for key, value in (tags or {}).items()}
        self.config = config
        self.on_run_start = on_run_start
        self.resume_run_id = resume_run_id
        self.set_experiment_kind = set_experiment_kind
        self.dataset_info = dataset_info
        self.model_info = model_info
        self.on_model_logged = on_model_logged

    def _guarded(self, handler, event) -> None:
        def report_failure(event):
            try:
                handler(event)
            except Exception:
                logger.exception("MLflow 기록 실패 (%s)", handler.__name__)
                raise

        super()._guarded(report_failure, event)

    def _handle_start(self, event) -> None:
        if self.resume_run_id is not None:
            if self.tracking_uri:
                mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.start_run(run_id=self.resume_run_id, log_system_metrics=self.log_system_metrics)
            self._run_active = True
            return

        if self.set_experiment_kind and self.experiment_name:
            ensure_experiment(self.tracking_uri, self.experiment_name)

        # LibreYOLO는 신규 Run을 직접 연다. MLflow는 이때 수집 환경 변수를 읽는다.
        options = {}
        if self.log_system_metrics is not None:
            options["MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING"] = str(self.log_system_metrics).lower()
        try:
            with _temporary_env(options):
                super()._handle_start(event)
        finally:
            if self._run_active and self.on_run_start is not None:
                self.on_run_start(mlflow.active_run().info.run_id)
        if self._run_active and self.tags:
            mlflow.set_tags(self.tags)
        if self._run_active and self.dataset_info is not None:
            self._log_training_datasets()
        if self._run_active and self.log_artifacts:
            if self.config is not None:
                mlflow.log_dict(self.config, "config.yaml")
            save_dir = Path(event.save_dir)
            applied_config = save_dir / "train_config.yaml"
            if applied_config.is_file():
                mlflow.log_artifact(str(applied_config))
            diff_path = save_dir / "config_diff.json"
            if diff_path.is_file():
                mlflow.log_artifact(str(diff_path))

    def _log_training_datasets(self) -> None:
        info = self.dataset_info
        if not info:
            return
        ds_dir = Path(info["dataset_dir"])
        for split, ctx in (("train", "training"), ("val", "validation")):
            log_dataset_input(
                ds_dir,
                str(info["dataset_name"]),
                split,
                str(info["dataset_hash"]),
                context=ctx,
                dataset_source=info.get("dataset_source"),
                split_hash=info.get("split_hash"),
            )

    def _log_external_model(self) -> None:
        info = self.model_info
        active = mlflow.active_run()
        if not info or active is None:
            return
        lm_id = create_external_logged_model(
            name=str(info["name"]),
            source_run_id=active.info.run_id,
            experiment_id=active.info.experiment_id,
            params=info.get("params"),
            tags=info.get("tags"),
        )
        mlflow.set_tag("model.logged_id", lm_id)
        reg_version = None
        if info.get("register_model"):
            reg_version = register_logged_model(
                tracking_uri=self.tracking_uri,
                logged_model_id=lm_id,
                role=str(info.get("role", "candidate")),
                model_family=str(info.get("family", "unknown")),
                tags=info.get("tags"),
            )
        if self.on_model_logged is not None:
            self.on_model_logged(lm_id, reg_version)

    def _handle_end(self, event) -> None:
        if not self._run_active:
            return
        if self.log_artifacts:
            save_dir = Path(event.save_dir)
            metrics_path = save_dir / "metrics.jsonl"
            if metrics_path.is_file():
                mlflow.log_artifact(str(metrics_path))
            if self.resume_run_id is not None and self.log_checkpoints:
                best_path = save_dir / "weights" / "best.pt"
                if best_path.is_file():
                    mlflow.log_artifact(str(best_path))
        if self.resume_run_id is None and self.model_info is not None:
            self._log_external_model()
        if self.resume_run_id is None:
            super()._handle_end(event)
        else:
            mlflow.end_run(status="FINISHED")
            self._run_active = False

    def mark_failed(self, status: str = "failed") -> None:
        if not self._run_active:
            return
        mlflow_status = "KILLED" if status == "interrupted" else "FAILED"
        try:
            mlflow.set_tag("experiment.status", status)
            mlflow.end_run(status=mlflow_status)
            self._run_active = False
        except Exception:
            logger.exception("실패 MLflow Run 상태 기록에 실패했습니다.")

    def close(self) -> None:
        try:
            self._teardown()
        except Exception:
            logger.exception("MLflow Run 종료에 실패했습니다.")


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


def build_training_extended_tags(
    base_tags: dict[str, str],
    options: dict,
    *,
    diff_tags_map: dict[str, str] | None = None,
    source_run_id: str | None = None,
    model_id: str | None = None,
) -> dict[str, str]:
    """학습 Run의 ADR-0009 확장 tag를 생성한다."""
    purpose = str(base_tags.get("purpose") or "manual")
    dataset = str(base_tags.get("dataset") or "unknown")
    dataset_hash = str(base_tags.get("dataset_hash") or "unknown")
    model_family = str(base_tags.get("model") or "unknown")

    extended = extended_tags(
        experiment_type="training",
        objective=options.get("experiment_objective") or purpose,
        change_target=options.get("change_target") or "finetuning",
        change_method=options.get("change_method") or "vanilla_finetune",
        model_role=options.get("model_role") or "candidate",
        dataset=dataset,
        dataset_hash=dataset_hash,
        baseline_run_id=options.get("baseline_run_id"),
        change_scope=str(options.get("change_scope") or "single"),
        secondary_targets=options.get("change_secondary_targets"),
        current_best_run_id=options.get("current_best_run_id"),
    )
    extended.update(
        {
            "model.family": model_family,
            "model.id": model_id or model_family,
            "dataset.name": dataset,
            "dataset.source": str(base_tags.get("dataset_source") or "unknown"),
            "dataset.split_hash": str(base_tags.get("split_hash") or "unknown"),
            "train.run_id": "none",
            "source.run_id": none_if_empty(source_run_id),
            "mlflow.source.git.commit": str(base_tags.get("git_commit") or "unknown"),
            "mlflow.source.git.branch": str(base_tags.get("git_branch") or "unknown"),
            "code.git_dirty": str(base_tags.get("git_dirty") or "unknown"),
            "local.run_id": str(base_tags.get("run_id") or "unknown"),
            "local.run_dir": str(base_tags.get("run_dir") or "unknown"),
        }
    )
    if diff_tags_map:
        extended.update(diff_tags_map)
    description = options.get("description")
    if isinstance(description, str) and description.strip():
        extended["mlflow.note.content"] = description.strip()
    return extended


def make_loggers(
    kind: str,
    experiment: str | None,
    run_name: str,
    tags: dict[str, str],
    options: dict,
    config: dict | None = None,
    *,
    on_run_start: Callable[[str], None] | None = None,
    resume_run_id: str | None = None,
    dataset_info: dict | None = None,
    model_info: dict | None = None,
    on_model_logged: Callable[[str, str | None], None] | None = None,
    diff_tags_map: dict[str, str] | None = None,
    source_run_id: str | None = None,
    model_id: str | None = None,
) -> list[TaggedMLflowLogger]:
    if kind == "none":
        return []
    if kind == "mlflow":
        merged_tags = dict(tags)
        use_extended = bool(options.get("extended_tags"))
        if use_extended:
            merged_tags.update(
                build_training_extended_tags(
                    merged_tags,
                    options,
                    diff_tags_map=diff_tags_map,
                    source_run_id=source_run_id,
                    model_id=model_id,
                )
            )
        return [
            TaggedMLflowLogger(
                tracking_uri=options.get("uri"),
                experiment_name=experiment,
                run_name=run_name,
                log_artifacts=bool(options.get("log_artifacts", True)),
                log_checkpoints=bool(options.get("log_checkpoints", True)),
                log_system_metrics=options.get("log_system_metrics"),
                tags=merged_tags,
                config=config,
                on_run_start=on_run_start,
                resume_run_id=resume_run_id,
                set_experiment_kind=use_extended,
                dataset_info=dataset_info,
                model_info=model_info,
                on_model_logged=on_model_logged,
            )
        ]
    raise ValueError(f"지원하지 않는 tracking kind입니다: {kind}")
