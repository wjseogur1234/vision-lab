import hashlib
from pathlib import Path

import pytest

from utils.files import read_csv, read_jsonl, sha256_file, write_csv


def test_sha256_file_returns_full_digest_or_prefix(tmp_path: Path):
    path = tmp_path / "w.pt"
    path.write_bytes(b"weights")
    expected = hashlib.sha256(b"weights").hexdigest()

    assert sha256_file(path) == expected
    assert sha256_file(path, 12) == expected[:12]
    with pytest.raises(FileNotFoundError):
        sha256_file(tmp_path / "missing.pt")


def test_write_csv_creates_parent_and_writes_none_as_empty(tmp_path: Path):
    path = tmp_path / "nested" / "rows.csv"

    write_csv(path, ("a", "b"), [{"a": 1, "b": None}])

    assert read_csv(path) == [{"a": "1", "b": ""}]


def test_write_csv_extra_keys_raise_unless_ignored(tmp_path: Path):
    rows = [{"a": 1, "extra": 2}]
    with pytest.raises(ValueError):
        write_csv(tmp_path / "raise.csv", ("a",), rows)

    write_csv(tmp_path / "ignore.csv", ("a",), rows, extrasaction="ignore")
    assert read_csv(tmp_path / "ignore.csv") == [{"a": "1"}]


def test_read_jsonl_skips_blank_lines(tmp_path: Path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")

    assert read_jsonl(path) == [{"a": 1}, {"a": 2}]
