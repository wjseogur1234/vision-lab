"""학습·추론·평가의 실행 기록과 실행 로그를 관리한다."""

import logging
import os
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

from tracking import layout, provenance, rundir
from tracking.progress import compact_exports, merge_log, sync_progress
from utils.file_io import write_json
from utils.logger import attach_file_handler, detach_handler

logger = logging.getLogger(__name__)


@contextmanager
def execution_log(run_dir: Path, *, phase: str = "execution") -> Iterator[None]:
    """단계에 관계없이 한 로그에 기록한다. 분산 실행의 보조 작업자는 분리한다."""
    path = run_dir / "execution.log"
    if (run_dir / "logs").is_dir():
        path = run_dir / "logs" / f"{phase}.log"
    elif (run_dir / ".hydra").is_dir():
        rank = int(os.environ.get("RANK", "0"))
        path = run_dir / (f"log-rank{rank:03d}.txt" if rank > 0 else "log.txt")
    handler = attach_file_handler(path, exclude=("libreyolo",))
    try:
        yield
    finally:
        detach_handler(handler)


def timestamp() -> str:
    return datetime.now(layout.KST).isoformat(timespec="microseconds")


def write_metadata(run_dir: Path, record: dict) -> None:
    """이관 시 현재 환경으로 과거 기록을 채우지 않는다."""
    if record.get("schema_version") == 2:
        # 환경과 데이터 정보는 run.json에 함께 기록한다.
        return
    source = record.get("provenance") or record
    target = layout.metadata(run_dir)
    groups = {
        "environment": ("git_commit", "git_branch", "git_dirty", "libreyolo_version", "torch_version"),
        "dataset": ("dataset", "dataset_source", "dataset_hash", "split", "split_hash",
                    "annotation_file", "annotation_sha256"),
    }
    for name, keys in groups.items():
        info = {k: source[k] for k in keys if k in source}
        if name == "environment":
            info["seed"] = record.get("seed")
        write_json(target / f"{name}.json", info)


def new_execution() -> dict:
    return {
        "started_at": timestamp(),
        "ended_at": None,
        "status": "running",
        "failed_stage": None,
        "error": None,
    }


def finish_execution(execution: dict, stage: str, error: BaseException | None = None) -> None:
    if error is None:
        execution["status"] = "completed"
    else:
        execution["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        execution["failed_stage"] = stage
        message = " ".join(str(error).splitlines())
        execution["error"] = f"{type(error).__name__}: {message}".rstrip(": ")
    execution["ended_at"] = timestamp()


def new_training_record(
    run_dir: Path,
    repo_dir: Path,
    *,
    task: str,
    sweep_id: str | None = None,
    hydra_job_num: int | None = None,
) -> dict:
    """최초 학습 기록을 만든다. 재개해도 최초 실행 ID와 시도 상태를 유지한다."""
    return {
        "schema_version": 1,
        "run_id": str(uuid.uuid4()),
        "run_name": run_dir.name,
        "mlflow_run_name": run_dir.name,
        "task": task,
        "run_dir": rundir.relative_path(run_dir, repo_dir),
        "mlflow_run_id": None,
        "logged_model_id": None,
        "registry_version": None,
        "sweep_id": sweep_id,
        "hydra_job_num": hydra_job_num,
        "execution": new_execution(),
        "provenance": None,
        "resumes": [],
    }


def add_resume(
    record: dict, *, checkpoint: str, sha256: str, extension: dict | None = None
) -> dict:
    """재개 검사가 끝난 뒤 새 시도를 추가한다.

    설정을 바꾸면 `extension`의 `config_changes`를 함께 남긴다. epoch를 늘리면
    `archived_best`도 남기며, 보존한 best.pt가 없으면 None이다.
    """
    attempt = {
        "number": len(record["resumes"]) + 1,
        "checkpoint": {
            "path": checkpoint,
            "sha256": sha256,
        },
        "start_epoch": None,
        "execution": new_execution(),
        "provenance": None,
    }
    if overlap := attempt.keys() & (extension or {}).keys():
        raise ValueError(f"재개 기록의 기본 항목은 바꿀 수 없습니다: {', '.join(sorted(overlap))}")
    attempt.update(extension or {})
    record["resumes"].append(attempt)
    return attempt


class TrainingAttempt:
    """현재 학습 단계와 종료할 로거를 보관한다."""

    def __init__(self, resources: ExitStack):
        self.stage = "setup"
        self._resources = resources
        self.loggers = []

    def attach_loggers(self, loggers: list) -> None:
        self.loggers = loggers
        for backend in reversed(loggers):
            self._resources.callback(backend.close)


@contextmanager
def training_attempt(run_dir: Path, record: dict, attempt: dict) -> Iterator[TrainingAttempt]:
    """학습 시도의 결과를 저장한 뒤 로거와 실행 로그를 차례로 닫는다."""
    execution = attempt["execution"]
    with ExitStack() as resources:
        progress = TrainingAttempt(resources)
        try:
            rundir.write_record(run_dir, record)
            resources.enter_context(execution_log(run_dir))
            try:
                yield progress
            finally:
                if record.get("schema_version") == 2:
                    sync_progress(run_dir)
                    merge_log(run_dir)
                    compact_exports(run_dir)
            finish_execution(execution, progress.stage)
            rundir.write_record(run_dir, record)
            # 학습기 종료 이벤트 뒤에 곡선과 최종 상태가 만들어진다.
            run_id = record.get("mlflow_run_id")
            if run_id and record.get("schema_version") == 2:
                for backend in progress.loggers:
                    upload = getattr(backend, "upload_final_artifacts", None)
                    if upload is not None:
                        try:
                            upload(run_id, run_dir)
                        except Exception:
                            logger.exception("MLflow 최종 아티팩트 업로드 실패: %s", run_id)
            logger.info("학습 종료: %s", record["run_dir"])
        except (Exception, KeyboardInterrupt) as error:
            logger.exception("실행 중단 (%s): %s", progress.stage, record["run_dir"])
            finish_execution(execution, progress.stage, error)
            for backend in progress.loggers:
                if hasattr(backend, "mark_failed"):
                    backend.mark_failed(execution["status"])
            try:
                rundir.write_record(run_dir, record)
            except OSError:
                logger.exception("실행 종료 상태를 저장할 수 없습니다.")
            if attempt.get("checkpoint") is None:
                try:
                    rundir.preserve_initial_config(run_dir)
                except OSError:
                    logger.exception("최초 학습 설정을 보존할 수 없습니다.")
            raise


def new_prediction_record(
    run_dir: Path,
    repo_dir: Path,
    *,
    model_fields: dict,
    prov: dict,
    split: str,
    annotation_file: Path,
    inference: dict,
) -> dict:
    """추론과 후속 평가가 공유할 실행 기록을 만든다."""
    return {
        "schema_version": 1,
        "id": str(uuid.uuid4()),
        "name": run_dir.name,
        "mlflow_run_name": None,
        "type": "evaluation",
        "status": "predicting",
        "run_dir": rundir.relative_path(run_dir, repo_dir),
        **model_fields,
        "dataset": prov["dataset"],
        "dataset_source": prov["dataset_source"],
        "dataset_hash": prov["dataset_hash"],
        "split": split,
        "split_hash": prov["split_hash"],
        "annotation_file": rundir.relative_path(annotation_file, repo_dir),
        "annotation_sha256": provenance.short_sha256(annotation_file),
        "inference": inference,
        "git_commit": prov["git_commit"],
        "git_branch": prov["git_branch"],
        "git_dirty": prov["git_dirty"],
        "libreyolo_version": provenance.libreyolo_version(),
        "torch_version": provenance.torch_version(),
        "mlflow_run_id": None,
        "predictions_sha256": None,
        "matches_sha256": None,
        "per_image_sha256": None,
        "created": timestamp(),
        "finished": None,
        "error": None,
    }


def start_evaluation(run_dir: Path, record: dict) -> None:
    """기존 실행 이름을 유지하고 평가 시작 상태를 저장한다."""
    record["status"] = "running" if record.get("schema_version") == 2 else "evaluating"
    record["finished"] = None
    record["error"] = None
    record["matches_sha256"] = None
    record["per_image_sha256"] = None
    record["mlflow_run_name"] = run_dir.name
    rundir.write_record(run_dir, record)


def finish_run(
    run_dir: Path,
    record: dict,
    *,
    status: Literal["predicted", "completed"] = "completed",
    error: BaseException | None = None,
) -> None:
    """추론과 평가는 최상위에 종료 상태를 쓴다. 중단도 실패로 기록한다."""
    if record.get("schema_version") == 2:
        if error is not None:
            record["status"] = "cancelled" if isinstance(error, KeyboardInterrupt) else "failed"
        elif status == "predicted" and record["kind"] == "eval":
            record["status"] = "running"
        else:
            record["status"] = "completed"
    else:
        record["status"] = "failed" if error is not None else status
    record["finished"] = timestamp()
    record["error"] = f"{type(error).__name__}: {error}" if error is not None else None
    rundir.write_record(run_dir, record)
