import fcntl
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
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
