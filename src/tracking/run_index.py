"""실행 기록에서 CSV를 만든다. 연구자가 작성한 Markdown에는 덮어쓰지 않는다."""

import fcntl
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from tracking.layout import metadata
from tracking.run_inputs import checked_inputs, load_inputs
from utils.file_io import read_json, write_csv


def _entry(root: Path, run: Path, index: dict) -> dict:
    path = metadata(run) / "run.json"
    record = read_json(path)
    prov = record.get("provenance") or record
    dataset = record.get("dataset") or prov.get("dataset")
    source = record.get("source_model") or {}
    pair = record.get("source_models") or {}
    execution = (record.get("resumes") or [record])[-1].get("execution", {})
    kind = record.get("kind") or record.get("run_kind") or run.parent.name
    splits = record.get("splits", [record.get("split", "train")])
    status = record.get("status") or execution.get("status")
    if record.get("experiment_status") == "invalid":
        status = "invalid"
    inputs = list(record.get("dataset_inputs", {}).values()) or checked_inputs(path, record, index)
    first = inputs[0] if inputs else {}
    status_input = "unverified" if index else "legacy"
    if any(r["status"] == "conflict" for r in index.get(record.get("run_id"), [])):
        status_input = "conflict"
    return {
        "run_id": record.get("run_id") or record.get("id"),
        "run_name": run.name,
        "experiment_name": record.get("experiment_name"),
        "task": record.get("task", root.name),
        "kind": kind,
        "splits": ",".join(splits),
        "status": status,
        "created_at": record.get("created_at") or record.get("created"),
        "finished_at": record.get("finished_at") or execution.get("ended_at"),
        "model": record.get("model") or prov.get("model") or record.get("model_id"),
        "dataset": dataset.get("name") if isinstance(dataset, dict) else dataset,
        "dataset_hash": prov.get("dataset_hash"),
        "split_hash": prov.get("split_hash"),
        "dataset_uid": first.get("uid"),
        "release_key": first.get("release_key"),
        "input_status": "verified" if first else status_input,
        "dataset_profile": first.get("profile"),
        "input_digest": first.get("input_digest") if kind in ("eval", "compare") else None,
        "source_run_id": source.get("run_id") or record.get("source_run_id"),
        "source_checkpoint": source.get("checkpoint"),
        "source_checkpoint_path": source.get("checkpoint_path"),
        "source_checkpoint_sha256": source.get("sha256"),
        "mlflow_run_id": (record.get("mlflow") or {}).get("run_id") or record.get("mlflow_run_id"),
        "eval_a": pair.get("run_a", {}).get("evaluation_run_id"),
        "eval_b": pair.get("run_b", {}).get("evaluation_run_id"),
        "record": path.relative_to(root).as_posix(),
    }


def refresh_index(root: Path) -> Path:
    """동시 갱신을 직렬화하고 완성된 CSV만 공개한다."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        runs = set()
        for pattern in ("*/run.json", "*/run-*/run.json", "*/*/*/metadata/run.json"):
            for path in root.glob(pattern):
                run = path.parents[1] if path.parent.name == "metadata" else path.parent
                if not run.is_symlink():
                    runs.add(run)
        repo = root.resolve().parents[2] if root.parent.name == "runs" else root
        index = load_inputs(repo)
        rows = [_entry(root, run, index) for run in sorted(runs)]
        if not rows:
            raise ValueError(f"실행 기록이 없습니다: {root}")
        target = root / "experiments.csv"
        with NamedTemporaryFile(dir=root, delete=False) as temp:
            staged = Path(temp.name)
        try:
            write_csv(staged, list(rows[0]), rows)
            staged.replace(target)
        finally:
            staged.unlink(missing_ok=True)
        note = root / "EXPERIMENTS.md"
        if not note.exists():
            note.write_text("# 실험 기록\n\n[실행 목록](experiments.csv)\n", encoding="utf-8")
        if root.name == "detect" and root.parent.name == "runs":
            # 보고서 생성 오류가 학습과 평가의 저장 상태를 바꾸지 않도록 격리한다.
            try:
                from tracking.dataset_reports import publish_reports

                publish_reports(root, rows)
            except Exception:
                logging.getLogger(__name__).exception("데이터셋 보고서 갱신 실패")
        return target
    finally:
        os.close(fd)


def build_index(root: Path) -> Path:
    return refresh_index(root)
