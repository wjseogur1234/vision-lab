from pathlib import Path

import mlflow
from libreyolo.training import MLflowLogger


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

    def _handle_start(self, event) -> None:
        super()._handle_start(event)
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


def make_loggers(
    kind: str,
    experiment: str | None,
    run_name: str,
    tags: dict[str, str],
    options: dict,
    config: dict | None = None,
) -> list:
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
            )
        ]
    raise ValueError(f"지원하지 않는 tracking kind입니다: {kind}")
