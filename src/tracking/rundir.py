"""실행 폴더를 만들고 잠금과 실행 기록을 관리한다."""

import fcntl
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from utils.file_io import read_json
from utils.logger import attach_file_handler, detach_handler

RUN_NUMBER = re.compile(r"run-([0-9]+)(?:__.*)?")
VALID_PREFIX = re.compile(r"^[a-z0-9]+$")


class RunDirBusy(RuntimeError):
    pass


def _sequence_number(entry_name: str, prefix: str) -> int | None:
    prefix_re = re.compile(rf"{re.escape(prefix)}-([0-9]+)(?:__.*)?")
    for pattern in (RUN_NUMBER, prefix_re):
        match = pattern.fullmatch(entry_name)
        if match:
            return int(match[1])
    return None


def claim(
    root: Path,
    name: str | None,
    *,
    prefix: str = "run",
    name_builder: Callable[[str], str] | None = None,
) -> Path:
    if not isinstance(prefix, str) or not VALID_PREFIX.fullmatch(prefix):
        raise ValueError(f"접두사는 영문 소문자·숫자여야 합니다: {prefix!r}")
    if name is not None and (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or Path(name).name != name
        or "\\" in name
    ):
        raise ValueError(f"실행명은 폴더 이름 하나여야 합니다: {name!r}")

    root.mkdir(parents=True, exist_ok=True)
    number = 1
    if name is None:
        numbers = (
            num
            for entry in root.iterdir()
            if entry.is_dir() and (num := _sequence_number(entry.name, prefix)) is not None
        )
        number = max(numbers, default=0) + 1
    while True:
        if name is None:
            seq = f"{prefix}-{number:03d}"
            folder_name = name_builder(seq) if name_builder is not None else seq
            candidate = root / folder_name
        else:
            candidate = root / (name if number == 1 else f"{name}_{number}")
        try:
            candidate.mkdir()
        except FileExistsError:
            number += 1
        else:
            return candidate


@contextmanager
def lock(run_dir: Path) -> Iterator[None]:
    fd = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RunDirBusy(f"실행 폴더를 이미 사용 중입니다: {run_dir}") from error
        yield
    finally:
        os.close(fd)


@contextmanager
def execution_log(run_dir: Path) -> Iterator[None]:
    """실행 중에만 execution.log를 연다. LibreYOLO는 자체 로그에 기록한다."""
    handler = attach_file_handler(run_dir / "execution.log", exclude=("libreyolo",))
    try:
        yield
    finally:
        detach_handler(handler)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def relative_path(path: Path, repo_dir: Path) -> str:
    return os.path.relpath(path.resolve(), repo_dir.resolve())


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


def preserve_initial_config(run_dir: Path) -> None:
    """처음 적용한 학습 설정을 train_config.initial.yaml로 한 번만 보존한다."""
    applied = run_dir / "train_config.yaml"
    initial = run_dir / "train_config.initial.yaml"
    if not applied.is_file() or initial.exists():
        return
    fd, temporary = tempfile.mkstemp(dir=run_dir, prefix=".train-config-", suffix=".yaml")
    try:
        with os.fdopen(fd, "wb") as destination, applied.open("rb") as source:
            shutil.copyfileobj(source, destination)
        os.replace(temporary, initial)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_record(run_dir: Path, record: dict) -> None:
    fd, temporary = tempfile.mkstemp(dir=run_dir, prefix=".run-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, run_dir / "run.json")
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_record(run_dir: Path) -> dict:
    path = run_dir / "run.json"
    record = read_json(path)
    if not isinstance(record, dict):
        raise TypeError(f"실행 기록은 JSON 객체여야 합니다: {path}")
    return record
