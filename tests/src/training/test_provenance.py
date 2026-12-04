import hashlib
import subprocess
from pathlib import Path

import yaml

from training.provenance import collect


def _init_git_repo(repo_dir: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "tester"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )


def test_collect_reads_metadata_split_hash_and_git_status(tmp_path: Path):
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    _init_git_repo(repo_dir)

    splits_rel = "configs/data/ped-v2.splits.yaml"
    splits_path = repo_dir / splits_rel
    splits_path.parent.mkdir(parents=True)
    splits_bytes = b"splits:\n  train: [LocA]\n"
    splits_path.write_bytes(splits_bytes)

    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)

    dataset_dir = tmp_path / "processed" / "ped-v2"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "metadata.yaml").write_text(
        yaml.safe_dump({"name": "aihub101-ped-v2", "splits_file": splits_rel}),
        encoding="utf-8",
    )

    clean = collect(dataset_dir, repo_dir)
    assert clean["dataset"] == "aihub101-ped-v2"
    assert clean["split_hash"] == hashlib.sha256(splits_bytes).hexdigest()[:12]
    assert clean["git_branch"] == "main"
    assert clean["git_dirty"] == "false"
    assert clean["git_commit"] != "unknown"

    (repo_dir / "untracked.txt").write_text("dirty", encoding="utf-8")
    dirty = collect(dataset_dir, repo_dir)
    assert dirty["git_dirty"] == "true"


def test_collect_falls_back_to_unknown_without_git_or_metadata(tmp_path: Path):
    dataset_dir = tmp_path / "ped-mini"
    dataset_dir.mkdir()
    non_git = tmp_path / "plain"
    non_git.mkdir()

    tags = collect(dataset_dir, non_git)
    assert tags == {
        "git_commit": "unknown",
        "git_branch": "unknown",
        "git_dirty": "unknown",
        "dataset": "ped-mini",
        "split_hash": "unknown",
    }
