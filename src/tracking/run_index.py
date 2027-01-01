"""실행 기록에서 CSV를 만든다. 연구자가 작성한 Markdown에는 덮어쓰지 않는다."""

import fcntl
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from tracking import run_archive, run_catalog
from tracking.layout import metadata
from tracking.run_identity import (
    REVIEW_ROLES,
    REVIEW_SPLITS,
    REVIEW_THRESHOLDS,
    browser_url,
    review_prefix,
    run_route,
    valid_stamp,
)
from tracking.run_inputs import checked_inputs, load_inputs
from utils.dataset_catalog import refresh_for
from utils.file_io import read_json, read_yaml, write_csv

logger = logging.getLogger(__name__)


def _review_uids(repo: Path) -> set[str]:
    """The audit landing dataset does not limit which registered releases can be reviewed."""
    try:
        registry = read_yaml(repo / "data/registry/datasets.yaml")
        if registry["schema_version"] != 1:
            raise ValueError("지원하지 않는 릴리스 목록")
        return {
            row["uid"] for row in registry["releases"]
            if row["profile"] == "full" and row["status"] == "verified"
        }
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning("검수 데이터셋 확인 보류")
        return set()


def _review_search(row, path, base, review_uids) -> str | None:
    """검수 후보에 한해 저장 뷰에서 사용할 검색어를 반환한다."""
    kind = row["kind"]
    if (row["dataset_uid"] not in review_uids or row["splits"] not in REVIEW_SPLITS
            or row["status"] != "completed" or kind not in run_catalog.REVIEW_FILES
            or not valid_stamp(row["run_name"])):
        return None
    record = read_json(path)
    if record.get("run_name") != row["run_name"]:
        return None
    if kind == "eval":
        protocol = record.get("protocol") or {}
        if (record.get("role") not in REVIEW_ROLES
                or (protocol.get("conf_fixed"), protocol.get("iou_match")) != REVIEW_THRESHOLDS):
            return None
    for name in run_catalog.REVIEW_FILES[kind]:
        link = path.parent / name
        if not link.is_symlink() or not link.is_file() or link.resolve() != base.resolve() / name:
            return None
    if kind == "eval":
        model = record.get("model_id") or record.get("model")
        return review_prefix(model) if model else None
    pair = record.get("source_models") or {}
    models = [pair.get(side, {}).get("model_id") for side in ("run_a", "run_b")]
    return review_prefix(*models) if all(models) else None


def _attach_ui(root: Path, rows: list[dict], repo: Path) -> None:
    """게시한 원본의 ID와 실제 작업 링크를 대조한 뒤 웹 UI 연결을 표시한다."""
    linked = [row for row in rows if (root / row["record"]).is_symlink()]
    if not linked or root.resolve() != run_archive.ROOT.resolve():
        return
    try:
        listings = run_catalog.listings(run_archive.URI)
    except (OSError, ValueError, KeyError):
        logger.warning("MLflow 연결 실패. 웹 UI 연결과 유효 상태 확인 보류")
        return
    review_uids = _review_uids(repo)
    candidates = []
    for row in linked:
        mid = row["mlflow_run_id"]
        item = listings.get(mid)
        path = root / row["record"]
        if not item or item["invalid"]:
            row["status"] = "invalid"
            continue
        eid = item["experiment_id"]
        try:
            base = run_archive.location(run_archive.STORE, eid, mid, item["artifact_uri"])
            if (item["local_id"] != row["run_id"] or not row["run_id"]
                    or item["kind"] != row["kind"] or str(row["mlflow_experiment_id"]) != eid
                    or path.resolve() != base.resolve() / "run.json"):
                raise ValueError("실행 ID 또는 링크 불일치")
        except (OSError, ValueError) as error:
            logger.warning("MLflow 연결 제외 %s (%s)", path, error)
            row["status"] = "invalid"
            continue
        if item.get("experiment_name"):
            row["experiment_name"] = item["experiment_name"]
        row["mlflow_run_name"] = item["title"]
        row["mlflow_url"] = browser_url(run_archive.URI, run_route(eid, mid))
        if item["finished"] and (search := _review_search(row, path, base, review_uids)):
            if os.getenv("FIFTYONE_CATALOG_MODE") == "val":
                if item["linked"] and item.get("review_status") == "linked" and row["splits"] == "val":
                    row["fiftyone_search"] = search
            else:
                candidates.append((row, search))
    evaluations = {row["run_id"] for row, _ in candidates if row["kind"] == "eval"}
    for row, search in candidates:
        if row["kind"] == "eval" or {row["eval_a"], row["eval_b"]} <= evaluations:
            row["fiftyone_search"] = search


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
    tracking = record.get("mlflow") or {}
    model = record.get("model") or prov.get("model") or record.get("model_id")
    if kind == "compare" and pair:
        models = [pair.get(side, {}).get("model_id") for side in ("run_a", "run_b")]
        if all(models):
            model = " vs ".join(models)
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
        "model": model,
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
        "mlflow_run_id": tracking.get("run_id") or record.get("mlflow_run_id"),
        "eval_a": pair.get("run_a", {}).get("evaluation_run_id"),
        "eval_b": pair.get("run_b", {}).get("evaluation_run_id"),
        "record": path.relative_to(root).as_posix(),
        "mlflow_experiment_id": tracking.get("experiment_id") or record.get("mlflow_experiment_id"),
        "recorded_experiment_name": record.get("experiment_name"),
        "mlflow_run_name": None,
        "mlflow_url": None,
        "fiftyone_search": None,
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
        repo = root.resolve().parents[2] if root.parent.name in ("runs", "workspace") else root
        index = load_inputs(repo)
        rows = [_entry(root, run, index) for run in sorted(runs)]
        _attach_ui(root, rows, repo)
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
        if root.name == "detect" and root.parent.name in ("runs", "workspace"):
            # 보고서 생성 오류가 학습과 평가의 저장 상태를 바꾸지 않도록 격리한다.
            try:
                from tracking.dataset_reports import publish_reports

                publish_reports(root, rows)
            except Exception:
                logger.exception("데이터셋 보고서 갱신 실패")
        refresh_for(target)
        return target
    finally:
        os.close(fd)


def build_index(root: Path) -> Path:
    return refresh_index(root)
