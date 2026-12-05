import logging
from collections.abc import Callable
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


class TaggedMLflowLogger(MLflowLogger):
    def __init__(
        self,
        *,
        tracking_uri: str | None = None,
        experiment_name: str | None = None,
        run_name: str | None = None,
        log_artifacts: bool = True,
        log_checkpoints: bool = True,
        tags: dict[str, str] | None = None,
        config: dict | None = None,
        on_run_start: Callable[[str], None] | None = None,
    ):
        super().__init__(
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
            run_name=run_name,
            log_artifacts=log_artifacts,
            log_checkpoints=log_checkpoints,
        )
        self.tags = {key: str(value) for key, value in (tags or {}).items()}
        self.config = config
        self.on_run_start = on_run_start

    def _guarded(self, handler, event) -> None:
        def report_failure(event):
            try:
                handler(event)
            except Exception:
                logger.exception("MLflow 기록 실패 (%s)", handler.__name__)
                raise

        super()._guarded(report_failure, event)

    def _handle_start(self, event) -> None:
        try:
            super()._handle_start(event)
        finally:
            if self._run_active and self.on_run_start is not None:
                self.on_run_start(mlflow.active_run().info.run_id)
        if self._run_active and self.tags:
            mlflow.set_tags(self.tags)
        if self._run_active and self.log_artifacts and self.config is not None:
            mlflow.log_dict(self.config, "config.yaml")

    def _handle_end(self, event) -> None:
        if self._run_active and self.log_artifacts:
            metrics_path = Path(event.save_dir) / "metrics.jsonl"
            if metrics_path.is_file():
                mlflow.log_artifact(str(metrics_path))
        super()._handle_end(event)

    def close(self) -> None:
        try:
            self._teardown()
        except Exception:
            logger.exception("MLflow Run 종료에 실패했습니다.")


def make_loggers(
    kind: str,
    experiment: str | None,
    run_name: str,
    tags: dict[str, str],
    options: dict,
    config: dict | None = None,
    *,
    on_run_start: Callable[[str], None] | None = None,
) -> list[TaggedMLflowLogger]:
    if kind == "none":
        return []
    if kind == "mlflow":
        return [
            TaggedMLflowLogger(
                tracking_uri=options.get("uri"),
                experiment_name=experiment,
                run_name=run_name,
                log_artifacts=bool(options.get("log_artifacts", True)),
                log_checkpoints=bool(options.get("log_checkpoints", True)),
                tags=tags,
                config=config,
                on_run_start=on_run_start,
            )
        ]
    raise ValueError(f"지원하지 않는 tracking kind입니다: {kind}")
