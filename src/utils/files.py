"""도메인 지식이 없는 파일 해시와 CSV·JSONL 입출력.

프로젝트의 다른 패키지를 import하지 않는다. 모든 패키지가 이 모듈을 쓸 수 있다.
"""

import csv
import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path


def sha256_file(path: Path, length: int | None = None) -> str:
    """파일의 SHA-256 16진 문자열을 돌려준다. `length`가 있으면 앞부분만 돌려준다."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    value = digest.hexdigest()
    return value[:length] if length else value


def write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[dict],
    *,
    extrasaction: str = "raise",
) -> None:
    """UTF-8 CSV를 쓴다. 상위 폴더가 없으면 만든다. `None` 값은 빈 칸이 된다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction=extrasaction)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]
