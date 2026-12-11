import hashlib
from pathlib import Path

import pytest

from utils.file_io import (
    read_csv,
    read_json,
    read_jsonl,
    read_yaml,
    sha256_file,
    write_csv,
    write_json,
    write_jsonl,
    write_yaml,
)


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


def test_write_jsonl_counts_lines_and_keeps_korean(tmp_path: Path):
    path = tmp_path / "nested" / "rows.jsonl"

    assert write_jsonl(path, ({"name": "보행자", "i": i} for i in range(2))) == 2

    assert path.read_text(encoding="utf-8") == (
        '{"name": "보행자", "i": 0}\n{"name": "보행자", "i": 1}\n'
    )
    assert read_jsonl(path) == [{"name": "보행자", "i": 0}, {"name": "보행자", "i": 1}]


def test_write_json_indents_and_ends_with_newline(tmp_path: Path):
    path = tmp_path / "nested" / "report.json"

    write_json(path, {"name": "보행자", "count": 2})

    assert path.read_text(encoding="utf-8") == '{\n  "name": "보행자",\n  "count": 2\n}\n'
    assert read_json(path) == {"name": "보행자", "count": 2}


def test_read_json_reads_bom_with_utf8_sig(tmp_path: Path):
    path = tmp_path / "raw.json"
    path.write_bytes('{"a": 1}'.encode("utf-8-sig"))

    assert read_json(path, encoding="utf-8-sig") == {"a": 1}
    with pytest.raises(ValueError):
        read_json(path)


def test_write_yaml_keeps_order_unless_sorted_and_writes_header(tmp_path: Path):
    data = {"b": "보행자", "a": 1}

    write_yaml(tmp_path / "kept.yaml", data, header="손으로 고치지 않는다.")
    write_yaml(tmp_path / "sorted.yaml", data, sort_keys=True)

    assert (tmp_path / "kept.yaml").read_text(encoding="utf-8") == (
        "# 손으로 고치지 않는다.\nb: 보행자\na: 1\n"
    )
    assert (tmp_path / "sorted.yaml").read_text(encoding="utf-8") == "a: 1\nb: 보행자\n"
    assert read_yaml(tmp_path / "kept.yaml") == data


def test_read_yaml_empty_file_is_none(tmp_path: Path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")

    assert read_yaml(path) is None
