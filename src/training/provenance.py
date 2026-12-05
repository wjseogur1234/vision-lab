import hashlib
import subprocess
from importlib.metadata import version
from pathlib import Path

import yaml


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


def collect(dataset_dir: Path, repo_dir: Path) -> dict[str, str]:
    meta_path = dataset_dir / "metadata.yaml"
    metadata = {}
    if meta_path.is_file():
        with meta_path.open(encoding="utf-8") as stream:
            metadata = yaml.safe_load(stream) or {}

    dataset_name = str(metadata.get("name") or dataset_dir.name)
    splits_file = metadata.get("splits_file")
    split_hash = file_sha256(repo_dir / splits_file) if splits_file else None

    commit = _run_git(repo_dir, "rev-parse", "HEAD") or "unknown"
    branch = _run_git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD") or "unknown"
    status = _run_git(repo_dir, "status", "--porcelain")
    dirty = "unknown" if status is None else ("true" if status else "false")

    return {
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": dirty,
        "dataset": dataset_name,
        "split_hash": split_hash[:12] if split_hash else "unknown",
    }
