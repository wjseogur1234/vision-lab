"""학습·추론·평가의 실행 기록과 실행 로그를 관리한다."""

import logging
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from tracking import provenance, rundir
from tracking.schema import format_eval_run_name
from utils.logger import attach_file_handler, detach_handler

logger = logging.getLogger(__name__)


@contextmanager
def execution_log(run_dir: Path, *, named: bool = False) -> Iterator[None]:
    """새 추론·평가는 실행명을 붙인다. 기존 execution.log 경로도 유지한다."""
    path = run_dir / "execution.log"
    if named and not path.exists() and not path.is_symlink():
        # 사용자 지정 이름은 파일 시스템의 한 구성요소 길이를 넘을 수 있다.
        filename = f"{run_dir.name}__execution.log"
        if len(filename.encode()) <= 255:
            path.symlink_to(filename)
    handler = attach_file_handler(path, exclude=("libreyolo",))
    try:
        yield
    finally:
        detach_handler(handler)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_execution() -> dict:
    return {
        "started_at": utc_now(),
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
    execution["ended_at"] = utc_now()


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
            yield progress
            finish_execution(execution, progress.stage)
            rundir.write_record(run_dir, record)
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
        "created": utc_now(),
        "finished": None,
        "error": None,
    }


def start_evaluation(run_dir: Path, record: dict, config: dict) -> None:
    """기존 실행 이름을 유지하고 평가 시작 상태를 저장한다."""
    record["status"] = "evaluating"
    record["finished"] = None
    record["error"] = None
    record["matches_sha256"] = None
    record["per_image_sha256"] = None
    if config.get("name") is None:
        record["mlflow_run_name"] = (
            run_dir.name
            if "__" in run_dir.name
            else format_eval_run_name(
                run_dir.name,
                str(record["split"]),
                str(record["model_id"]),
                str(record.get("role") or "candidate"),
                str(record.get("dataset") or "unknown"),
            )
        )
    rundir.write_record(run_dir, record)


def finish_run(
    run_dir: Path,
    record: dict,
    *,
    status: Literal["predicted", "completed"] = "completed",
    error: BaseException | None = None,
) -> None:
    """추론과 평가는 최상위에 종료 상태를 쓴다. 중단도 실패로 기록한다."""
    record["status"] = "failed" if error is not None else status
    record["finished"] = utc_now()
    record["error"] = f"{type(error).__name__}: {error}" if error is not None else None
    rundir.write_record(run_dir, record)
