import hashlib
import json
import logging
import re
import subprocess
from importlib.metadata import version
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


def _run_git(repo_dir: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def libreyolo_version() -> str:
    return version("libreyolo")


def file_sha256(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except (FileNotFoundError, IsADirectoryError):
        return None
    return digest.hexdigest()


def source_run_id(weights: Path) -> str | None:
    """가중치가 다른 실행의 weights/ 폴더에 있으면 그 실행의 run_id를 돌려준다."""
    if weights.parent.name != "weights":
        return None
    record_path = weights.parent.parent / "run.json"
    if not record_path.is_file():
        return None
    # rundir.read_record와 같은 읽기다. training 모듈끼리 import하지 않으려고 직접 읽는다.
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        logger.warning("가중치 출처의 실행 기록을 읽을 수 없습니다: %s", error)
        return None
    if not isinstance(record, dict):
        logger.warning("가중치 출처의 실행 기록이 JSON 객체가 아닙니다: %s", record_path)
        return None
    return record.get("run_id") or None


def _dataset_hash(dataset_dir: Path) -> str:
    pointer = dataset_dir.parent / f"{dataset_dir.name}.dvc"
    try:
        document = yaml.safe_load(pointer.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError):
        return "unknown"
    outputs = document.get("outs") if isinstance(document, dict) else None
    if not isinstance(outputs, list) or not outputs or not isinstance(outputs[0], dict):
        return "unknown"
    md5 = outputs[0].get("md5")
    if isinstance(md5, str) and re.fullmatch(r"[0-9a-fA-F]{32}(?:\.dir)?", md5):
        return md5[:12]
    return "unknown"


def _split_hash(splits_file: str, repo_dir: Path) -> str | None:
    path = Path(splits_file)
    digest = file_sha256(repo_dir / path)
    if digest is None and path.parent == Path("configs/data") and path.name.endswith(".splits.yaml"):
        digest = file_sha256(repo_dir / "configs/prep/splits" / path.name)
    return digest


def collect(dataset_dir: Path, repo_dir: Path) -> dict[str, str]:
    meta_path = dataset_dir / "metadata.yaml"
    metadata = {}
    if meta_path.is_file():
        with meta_path.open(encoding="utf-8") as stream:
            metadata = yaml.safe_load(stream) or {}

    dataset_name = str(metadata.get("name") or dataset_dir.name)
    source = metadata.get("dataset_folder")
    if isinstance(source, list) and all(isinstance(folder, str) for folder in source):
        source = ",".join(source)
    splits_file = metadata.get("splits_file")
    split_hash = _split_hash(splits_file, repo_dir) if splits_file else None

    commit = _run_git(repo_dir, "rev-parse", "HEAD") or "unknown"
    branch = _run_git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD") or "unknown"
    status = _run_git(repo_dir, "status", "--porcelain")
    dirty = "unknown" if status is None else ("true" if status else "false")

    return {
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": dirty,
        "dataset": dataset_name,
        "dataset_source": source if isinstance(source, str) and source else "unknown",
        "dataset_hash": _dataset_hash(dataset_dir),
        "split_hash": split_hash[:12] if split_hash else "unknown",
    }
