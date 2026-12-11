import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import mlflow
from libreyolo.training import MLflowLogger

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
        if self._run_active and self.log_artifacts:
            if self.config is not None:
                mlflow.log_dict(self.config, "config.yaml")
            applied_config = Path(event.save_dir) / "train_config.yaml"
            if applied_config.is_file():
                mlflow.log_artifact(str(applied_config))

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
        if self.resume_run_id is None:
            super()._handle_end(event)
        else:
            mlflow.end_run(status="FINISHED")
            self._run_active = False

    def mark_failed(self) -> None:
        if not self._run_active:
            return
        try:
            mlflow.set_tag("experiment.status", "failed")
            mlflow.end_run(status="FAILED")
            self._run_active = False
        except Exception:
            logger.exception("실패 MLflow Run 상태 기록에 실패했습니다.")

    def close(self) -> None:
        try:
            self._teardown()
        except Exception:
            logger.exception("MLflow Run 종료에 실패했습니다.")


def none_if_empty(value: object) -> str:
    """MLflow tag·param 값. `None`이나 빈 문자열은 `none`으로 쓴다."""
    if value is None:
        return "none"
    text = str(value).strip()
    return text if text else "none"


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
) -> dict[str, str]:
    """학습·평가 Run이 같이 쓰는 확장 tag 8개(mlflow-tracking-spec 7.3절).

    평가 Run만 쓰는 `train.run_id`는 호출하는 쪽이 더한다.
    """
    return {
        "experiment.type": experiment_type,
        "experiment.objective": str(objective),
        "change.target": str(change_target),
        "change.method": str(change_method),
        "model.role": str(model_role),
        "dataset.version": f"{dataset}@{dataset_hash}",
        "baseline.run_id": none_if_empty(baseline_run_id),
        "experiment.status": str(experiment_status),
    }


def build_training_extended_tags(base_tags: dict[str, str], options: dict) -> dict[str, str]:
    """학습 Run의 확장 tag를 생성한다(mlflow-tracking-spec 7.3절)."""
    purpose = str(base_tags.get("purpose") or "manual")
    extended = extended_tags(
        experiment_type="training",
        objective=options.get("experiment_objective") or purpose,
        change_target=options.get("change_target") or "training",
        change_method=options.get("change_method") or "vanilla_finetune",
        model_role=options.get("model_role") or "candidate",
        dataset=str(base_tags.get("dataset") or "unknown"),
        dataset_hash=str(base_tags.get("dataset_hash") or "unknown"),
        baseline_run_id=options.get("baseline_run_id"),
    )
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
) -> list[TaggedMLflowLogger]:
    if kind == "none":
        return []
    if kind == "mlflow":
        merged_tags = dict(tags)
        if options.get("extended_tags"):
            merged_tags.update(build_training_extended_tags(merged_tags, options))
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
            )
        ]
    raise ValueError(f"지원하지 않는 tracking kind입니다: {kind}")
