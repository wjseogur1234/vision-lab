import fcntl
import json
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

RUN_NUMBER = re.compile(r"run-([0-9]+)")


class RunDirBusy(RuntimeError):
    pass


def claim(root: Path, name: str | None) -> Path:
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
            int(match[1])
            for entry in root.iterdir()
            if (match := RUN_NUMBER.fullmatch(entry.name)) and entry.is_dir()
        )
        number = max(numbers, default=0) + 1
    while True:
        if name is None:
            candidate = root / f"run-{number:03d}"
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


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
    with path.open(encoding="utf-8") as stream:
        record = json.load(stream)
    if not isinstance(record, dict):
        raise TypeError(f"실행 기록은 JSON 객체여야 합니다: {path}")
    return record
