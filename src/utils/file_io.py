"""파일 해시와 JSON·JSONL·YAML·CSV 입출력.

형식 규칙을 여기서 한 번만 정한다.

- 문자 인코딩은 UTF-8이다. BOM이 있는 원본 JSON은 `encoding="utf-8-sig"`로 읽는다.
- JSON은 `ensure_ascii=False`로 쓴다. 파일 하나짜리 JSON은 2칸 들여쓰고 끝에 줄바꿈을 붙인다.
- YAML은 `allow_unicode=True`로 쓴다. 키 순서는 기본으로 유지한다.
- 쓰기 함수는 상위 폴더가 없으면 만든다.
"""

import csv
import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import yaml


def sha256_file(path: Path, length: int | None = None) -> str:
    """파일의 SHA-256 16진 문자열을 돌려준다. `length`가 있으면 앞부분만 돌려준다."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    value = digest.hexdigest()
    return value[:length] if length else value


def read_json(path: Path, *, encoding: str = "utf-8") -> Any:
    return json.loads(Path(path).read_text(encoding=encoding))


def write_json(path: Path, data: Any) -> None:
    """2칸 들여쓴 JSON을 쓴다. 끝에 줄바꿈을 붙인다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    """한 줄에 JSON 하나씩 읽는다. 빈 줄은 건너뛴다."""
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, records: Iterable[Any]) -> int:
    """한 줄에 JSON 하나씩 쓴다. 쓴 줄 수를 돌려준다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_yaml(path: Path) -> Any:
    """YAML을 읽는다. 빈 파일이면 `None`이다."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def write_yaml(
    path: Path,
    data: Any,
    *,
    sort_keys: bool = False,
    header: str | None = None,
) -> None:
    """YAML을 쓴다. `header`가 있으면 첫 줄에 `# <header>` 주석을 쓴다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(data, allow_unicode=True, sort_keys=sort_keys)
    if header:
        text = f"# {header}\n{text}"
    path.write_text(text, encoding="utf-8")


def write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[dict],
    *,
    extrasaction: str = "raise",
) -> None:
    """CSV를 쓴다. `None` 값은 빈 칸이 된다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction=extrasaction)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))
