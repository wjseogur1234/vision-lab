"""실행 폴더를 만들고 잠금과 실행 기록을 관리한다."""

import fcntl
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from tracking.layout import metadata
from utils.file_io import read_json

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
        # 정리한 로컬 실행과 MLflow의 과거 실행 번호가 겹치지 않게 한다.
        offset = root / f".{prefix}-offset"
        reserved = int(offset.read_text(encoding="utf-8")) if offset.is_file() else 0
        number = max(reserved, max(numbers, default=0)) + 1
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


def relative_path(path: Path, repo_dir: Path) -> str:
    return os.path.relpath(path.resolve(), repo_dir.resolve())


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


def _snapshot(record: dict) -> dict:
    """새 실행은 공개 형식으로 저장한다. 이전 형식의 읽기와 재개를 지원한다."""
    if record.get("schema_version") != 2:
        return record
    data = record.copy()
    if record["kind"] in {"train", "smoke"}:
        execution = (record.get("resumes") or [record])[-1]["execution"]
        data["status"] = execution["status"]
        if data["status"] == "interrupted":
            data["status"] = "cancelled"
        data["finished_at"] = execution.get("ended_at")
    else:
        data["dataset"] = data.pop("dataset_info")
        for key in ("id", "name", "created", "type"):
            data.pop(key, None)
        end = data.pop("finished", None)
        data["finished_at"] = None if data["status"] == "running" else end
    data["mlflow"] = {
        "experiment_id": data.pop("mlflow_experiment_id", None),
        "run_id": data.pop("mlflow_run_id", None),
        "source_run_id": data.get("train_mlflow_run_id"),
    }
    return data


def write_record(run_dir: Path, record: dict) -> None:
    record = _snapshot(record)
    run_dir = metadata(run_dir)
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
    if record.get("schema_version") == 2:
        from tracking.run_index import refresh_index

        refresh_index(run_dir.parent)


def read_record(run_dir: Path) -> dict:
    path = metadata(run_dir) / "run.json"
    record = read_json(path)
    if not isinstance(record, dict):
        raise TypeError(f"실행 기록은 JSON 객체여야 합니다: {path}")
    if record.get("schema_version") == 2:
        mlflow = record.pop("mlflow")
        record["mlflow_run_id"] = mlflow["run_id"]
        record["mlflow_experiment_id"] = mlflow.get("experiment_id")
        if record["kind"] in {"eval", "infer", "compare"}:
            record["dataset_info"] = record["dataset"]
            record["dataset"] = record["dataset_info"]["name"]
            record["id"] = record["run_id"]
            record["name"] = record["run_name"]
            record["finished"] = record["finished_at"]
    return record
