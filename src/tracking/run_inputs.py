"""실행 당시의 원본과 대조할 수 있는 입력별 외부 색인."""

import csv
from collections import defaultdict
from pathlib import Path

from utils.file_io import read_json, sha256_file

INDEX = Path("data/registry/run-inputs.csv")


def load_inputs(repo: Path) -> dict[str, list[dict]]:
    path = repo / INDEX
    result = defaultdict(list)
    seen = set()
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = tuple(
                    row[k] for k in ("tracking_store", "run_id", "role", "attempt", "split")
                )
                if key in seen:
                    raise ValueError(f"실행 입력 중복: {key}")
                seen.add(key)
                result[row["run_id"]].append(row)
    return dict(result)


def checked_inputs(path: Path, record: dict, index: dict, *, history_only=False) -> list[dict]:
    """실행 ID가 같아도 원본 기록이나 실제 MLflow ID가 다르면 연결하지 않는다."""
    rows = index.get(record.get("run_id"), [])
    if not rows:
        return []
    sha = sha256_file(path)
    mlflow_id = (record.get("mlflow") or {}).get("run_id") or record.get("mlflow_run_id")
    if any(
        row["record_sha256"] != sha
        or row["mlflow_run_id"] != mlflow_id
        or (row["status"] != "verified" and not history_only)
        for row in rows
    ):
        return []
    return rows


def find(registry, reference: str, profile: str | None = None):
    """검증된 키를 양방향 조회한다. 원본 이름과 Run ID로는 보류 사유도 읽는다."""
    repo = registry.repo
    index = load_inputs(repo)
    refs = [
        rows for run_id, rows in index.items() if reference in (run_id, rows[0]["mlflow_run_id"])
    ]
    if not refs and registry.candidates(reference, profile):
        row = registry.lookup(reference, profile=profile)
        refs = [rows for rows in index.values() if any(r["uid"] == row["uid"] for r in rows)]
    elif not refs:
        refs = [
            rows
            for rows in index.values()
            if rows[0]["original_ref"] == reference and rows[0]["status"] != "verified"
        ]
        if not refs:
            raise ValueError("등록되지 않은 실행 또는 릴리스입니다.")
    for rows in refs:
        path = repo / rows[0]["run_path"] / "run.json"
        record = read_json(path)
        if checked_inputs(path, record, index, history_only=True) != rows:
            raise ValueError(f"원본 실행을 확인할 수 없습니다: {path}")
        for entry in rows:
            if profile and entry["profile"] != profile:
                raise ValueError("입력 프로필 불일치")
            if entry["status"] != "verified":
                yield {**entry, "uid": "", "release_key": ""}
                continue
            row = registry.lookup(entry["uid"], profile=profile)
            if (
                row["release_key"] != entry["release_key"]
                or row["split_digests"][entry["split"]] != entry["split_digest"]
            ):
                raise ValueError("실행 입력과 릴리스가 다릅니다.")
            if entry["metrics_sha256"] and (
                sha256_file(path.with_name("metrics.json")) != entry["metrics_sha256"]
            ):
                raise ValueError("원본 지표가 변경되었습니다.")
            yield entry
