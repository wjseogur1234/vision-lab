"""LibreYOLO 학습 시작과 종료, 재개 시 MLflow에 실행 정보를 기록한다."""

import logging
from collections.abc import Callable
from pathlib import Path

import mlflow
from libreyolo.training import MLflowLogger
from libreyolo.training.loggers.base import epoch_metrics

from tracking import common, layout, run_archive, rundir
from tracking.progress import compact_exports, sync_progress, validation_metrics
from tracking.schema import format_logged_model_name, none_if_empty
from utils.file_io import sha256_file

logger = logging.getLogger(__name__)


class TaggedMLflowLogger(MLflowLogger):
    def __init__(
        self,
        *,
        tracking_uri: str | None = None,
        experiment_name: str | None = None,
        run_name: str | None = None,
        log_artifacts: bool = True,
        log_checkpoints: bool = False,
        log_system_metrics: bool | None = None,
        tags: dict[str, str] | None = None,
        config: dict | None = None,
        on_run_start: Callable[[str], None] | None = None,
        resume_run_id: str | None = None,
        set_experiment_kind: bool = False,
        dataset_info: dict | None = None,
        model_info: dict | None = None,
        on_model_logged: Callable[[str, str | None], None] | None = None,
        resume_tags: dict[str, str] | None = None,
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
        # 재개할 때만 붙인다. 최초 Run의 출처 tag는 덮지 않는다.
        self.resume_tags = {key: str(value) for key, value in (resume_tags or {}).items()}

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
            if self.resume_tags:
                mlflow.set_tags(self.resume_tags)
            return

        if self.set_experiment_kind and self.experiment_name:
            common.ensure_experiment(self.tracking_uri, self.experiment_name, kind="train")

        # LibreYOLO는 신규 Run을 직접 연다. MLflow는 이때 수집 환경 변수를 읽는다.
        options = {}
        if self.log_system_metrics is not None:
            options["MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING"] = str(self.log_system_metrics).lower()
        try:
            with common.temporary_env(options):
                super()._handle_start(event)
        finally:
            if self._run_active and self.on_run_start is not None:
                self.on_run_start(mlflow.active_run().info.run_id)
        if self._run_active and self.tags:
            mlflow.set_tags(self.tags)
        if self._run_active and self.dataset_info is not None:
            self._log_training_datasets()
        if self._run_active and self.log_artifacts:
            if run_archive.managed(Path(event.save_dir), self.tracking_uri):
                return  # 종료 후 확정된 설정과 지표를 한 번에 게시한다.
            if self.config is not None:
                mlflow.log_dict(self.config, "config.yaml")
            save_dir = Path(event.save_dir)
            applied_config = save_dir / "train_config.yaml"
            if applied_config.is_file():
                mlflow.log_artifact(str(applied_config))
            diff_path = layout.configuration(save_dir) / "config_diff.json"
            if diff_path.is_file():
                mlflow.log_artifact(str(diff_path))

    def _log_training_datasets(self) -> None:
        info = self.dataset_info
        if not info:
            return
        ds_dir = Path(info["dataset_dir"])
        for split, ctx in (("train", "training"), ("val", "validation")):
            common.log_dataset_input(
                ds_dir,
                str(info["dataset_name"]),
                split,
                str(info["dataset_hash"]),
                context=ctx,
                dataset_source=info.get("dataset_source"),
                split_hash=info.get("split_hash"),
                identity=info.get("inputs", {}).get("train" if split == "train" else "validation"),
            )

    def _log_external_model(self) -> None:
        info = self.model_info
        active = mlflow.active_run()
        if not info or active is None:
            return
        lm_id = common.create_external_logged_model(
            name=str(info["name"]),
            source_run_id=active.info.run_id,
            experiment_id=active.info.experiment_id,
            params=info.get("params"),
            tags=info.get("tags"),
        )
        mlflow.set_tag("model.logged_id", lm_id)
        reg_version = None
        if info.get("register_model"):
            reg_version = common.register_logged_model(
                tracking_uri=self.tracking_uri,
                logged_model_id=lm_id,
                role=str(info.get("role", "candidate")),
                model_family=str(info.get("family", "unknown")),
                tags=info.get("tags"),
            )
        if self.on_model_logged is not None:
            self.on_model_logged(lm_id, reg_version)

    def _handle_epoch_end(self, event) -> None:
        if not self._run_active:
            return
        metrics = epoch_metrics(event)
        val = {key[4:]: value for key, value in metrics.items() if key.startswith("val/")}
        unique = validation_metrics(val)
        metrics = {
            key.replace("(", "_").replace(")", "_"): value
            for key, value in metrics.items()
            if not key.startswith("val/") or key[4:] in unique
        }
        mlflow.log_metrics(metrics, step=event.epoch)

    def _handle_end(self, event) -> None:
        if not self._run_active:
            return
        save_dir = Path(event.save_dir)
        best_path = save_dir / "weights" / "best.pt"
        if self.log_artifacts:
            metrics_path = save_dir / "metrics.jsonl"
            if (save_dir / ".hydra").is_dir() and not (save_dir / "metadata").is_dir():
                sync_progress(save_dir)
                compact_exports(save_dir)
                metrics_path = save_dir / "progress.json"
            if metrics_path.is_file() and not run_archive.managed(save_dir, self.tracking_uri):
                mlflow.log_artifact(str(metrics_path))
            if self.log_checkpoints and best_path.is_file():
                mlflow.log_artifact(str(best_path), artifact_path="checkpoints")
        if self.resume_run_id is None and self.model_info is not None:
            if best_path.is_file():
                tags = self.model_info.setdefault("tags", {})
                tags["model.weights_sha256"] = sha256_file(best_path)
            self._log_external_model()
        if self.resume_run_id is None and not run_archive.managed(save_dir, self.tracking_uri):
            # 기본 로거가 같은 best.pt를 아티팩트 루트에 한 번 더 올리지 않도록 한다.
            enabled = self.log_checkpoints
            try:
                self.log_checkpoints = False
                super()._handle_end(event)
            finally:
                self.log_checkpoints = enabled
        else:
            mlflow.end_run(status="FINISHED")
            self._run_active = False

    def upload_final_artifacts(self, run_id: str, run_dir: Path) -> None:
        """학습기 종료 후 확정된 파일을 원래 Run에 올린다."""
        if not self.log_artifacts or run_archive.managed(run_dir, self.tracking_uri):
            return
        client = mlflow.MlflowClient(tracking_uri=self.tracking_uri)
        client.log_artifact(run_id, str(run_dir / "run.json"))
        for name in ("loss_curve.png", "val_ap_curve.png"):
            path = layout.artifacts(run_dir) / "figures" / name
            if path.is_file():
                client.log_artifact(run_id, str(path), artifact_path="figures")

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

    extended = common.extended_tags(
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
    extended.update(common.source_tags(base_tags, model_id=model_id))
    extended["train.run_id"] = "none"
    extended["source.run_id"] = none_if_empty(source_run_id)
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
    resume_tags: dict[str, str] | None = None,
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
                log_checkpoints=options.get("log_checkpoints") is True,
                log_system_metrics=options.get("log_system_metrics"),
                tags=merged_tags,
                config=config,
                on_run_start=on_run_start,
                resume_run_id=resume_run_id,
                set_experiment_kind=True,
                dataset_info=dataset_info,
                model_info=model_info,
                on_model_logged=on_model_logged,
                resume_tags=resume_tags,
            )
        ]
    raise ValueError(f"지원하지 않는 tracking kind입니다: {kind}")


def _training_model_info(
    config: dict, run_dir: Path, repo_dir: Path, record: dict, model: str
) -> dict:
    options = config["tracking"]
    train = config.get("train", {})
    role = str(options.get("model_role") or "candidate")
    seq = record["run_id"][:8]
    return {
        "name": format_logged_model_name(model, seq),
        "family": model,
        "role": role,
        "register_model": bool(options.get("register_model", False)),
        "params": {key: str(train.get(key, "")) for key in ("imgsz", "epochs", "batch")},
        "tags": {
            "model.id": f"{model}.{seq}.best",
            "model.family": model,
            "model.role": role,
            "model.weights": rundir.relative_path(run_dir / "weights" / "best.pt", repo_dir),
            "local.run_dir": record["run_dir"],
        },
    }


def make_run_loggers(
    config: dict,
    *,
    repo_dir: Path,
    run_dir: Path,
    dataset_dir: Path,
    record: dict,
    tags: dict[str, str],
    resuming: bool,
    resume_tags: dict[str, str] | None = None,
) -> list[TaggedMLflowLogger]:
    """신규 학습의 기록을 준비한다. 재개 시 원래 Run의 기록 방식을 유지한다.

    `resume_tags`는 재개한 Run에만 붙인다. 예: 늘린 epoch.
    """
    options = config["tracking"]
    kind = options["kind"]
    resume_id = None
    if resuming:
        resume_id = record["mlflow_run_id"]
        kind = "mlflow" if resume_id else "none"

    def save_mlflow_id(run_id: str) -> None:
        record["mlflow_run_id"] = run_id
        if record.get("schema_version") == 2 and mlflow.active_run() is not None:
            record["mlflow_experiment_id"] = mlflow.active_run().info.experiment_id
        rundir.write_record(run_dir, record)

    def save_logged_model(logged_model_id: str, registry_version: str | None) -> None:
        record["logged_model_id"] = logged_model_id
        if registry_version is not None:
            record["registry_version"] = registry_version
        rundir.write_record(run_dir, record)

    run_name = record["run_name"]
    if record.get("experiment_name"):
        tags = {
            **tags,
            **layout.model_tags(config, tags["model"]),
            **common.dvc_tags(record),
            **common.input_tags(record),
            "experiment.name": record["experiment_name"],
            "task": record.get("task", "detect"),
            "kind": record.get("kind", "train"),
            "split": ",".join(record.get("splits", ["train", "val"])),
            "seed": str(record.get("seed")),
        }
    extended = {}
    if kind == "mlflow" and not resuming and record.get("schema_version") == 2:
        run_name = layout.mlflow_run_name(run_dir.name, f"{tags['model']}.{record['run_id'][:8]}")
        record["mlflow_run_name"] = run_name
    if kind == "mlflow" and not resuming and options.get("extended_tags"):
        diff = common.record_config_diff(config, repo_dir, run_dir, tracking_uri=options.get("uri"))
        rundir.write_record(run_dir, record)
        model_info = _training_model_info(config, run_dir, repo_dir, record, tags["model"])
        extended = {
            "dataset_info": {
                "dataset_dir": str(dataset_dir),
                "dataset_name": tags["dataset"],
                "dataset_hash": tags["dataset_hash"],
                "dataset_source": tags["dataset_source"],
                "split_hash": tags["split_hash"],
                "inputs": record.get("dataset_inputs", {}),
            },
            "model_info": model_info,
            "model_id": model_info["tags"]["model.id"],
            "on_model_logged": save_logged_model,
            "diff_tags_map": diff,
            "source_run_id": record.get("source_run_id"),
        }

    return make_loggers(
        kind=kind,
        experiment=options.get("experiment"),
        run_name=run_name,
        tags={**tags, "run_id": record["run_id"], "run_dir": record["run_dir"]},
        options=options,
        config=config if options.get("log_config", True) else None,
        on_run_start=save_mlflow_id,
        resume_run_id=resume_id,
        resume_tags=resume_tags if resuming else None,
        **extended,
    )
