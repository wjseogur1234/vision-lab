import fcntl
import json
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

VERSION_SUFFIX = re.compile(r"^(?P<base>.+)-v(?P<number>\d+)$")


class RunDirBusy(RuntimeError):
    pass


def claim(root: Path, name: str, *, default_name: str | None = None) -> Path:
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError(f"실행명은 폴더 이름 하나여야 합니다: {name!r}")

    root.mkdir(parents=True, exist_ok=True)
    # 기본 실행명 끝의 -vN은 데이터셋 버전이다.
    version = VERSION_SUFFIX.fullmatch(name) if name != default_name else None
    base = version["base"] if version else name
    number = int(version["number"]) if version else 1
    candidate = root / name
    while True:
        try:
            candidate.mkdir()
        except FileExistsError:
            number += 1
            candidate = root / f"{base}-v{number}"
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
