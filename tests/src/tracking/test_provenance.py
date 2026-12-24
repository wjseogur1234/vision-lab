import hashlib
import subprocess
from importlib.metadata import version
from pathlib import Path

import pytest
import yaml

from tracking.provenance import (
    collect,
    file_sha256,
    libreyolo_version,
    source_run_id,
    torch_version,
)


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


@pytest.mark.parametrize("splits_dir", ["configs/data", "configs/prep/splits"])
def test_collect_reads_metadata_split_hash_and_git_status(tmp_path: Path, splits_dir: str):
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    _init_git_repo(repo_dir)

    splits_rel = "configs/data/ped-v2.splits.yaml"
    splits_path = repo_dir / splits_dir / Path(splits_rel).name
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
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    assert clean["git_commit"] == commit

    (repo_dir / "untracked.txt").write_text("dirty", encoding="utf-8")
    dirty = collect(dataset_dir, repo_dir)
    assert dirty["git_dirty"] == "true"


def test_processed_alias_uses_real_name_without_editing_metadata(tmp_path):
    folder = tmp_path / "data/processed/full/standard-v1"
    folder.mkdir(parents=True)
    alias = folder.with_name("legacy")
    alias.symlink_to(folder.name, target_is_directory=True)
    metadata = folder / "metadata.yaml"
    metadata.write_text("name: legacy\n")
    assert collect(alias, tmp_path)["dataset"] == collect(folder, tmp_path)["dataset"] == folder.name
    assert metadata.read_text() == "name: legacy\n"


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
        "dataset_source": "unknown",
        "dataset_hash": "unknown",
        "split_hash": "unknown",
    }


@pytest.mark.parametrize(("folder", "expected"), [("101", "101"), (["101", "110"], "101,110")])
def test_collect_reads_dataset_source_and_dvc_hash(tmp_path, folder, expected):
    dataset = tmp_path / "person-v3"
    dataset.mkdir()
    (dataset / "metadata.yaml").write_text(yaml.safe_dump({"dataset_folder": folder}))
    (tmp_path / "person-v3.dvc").write_text("outs:\n- md5: 7ccf2d143be24f83e0b88feee2d8e656.dir\n")
    tags = collect(dataset, tmp_path)
    assert tags["dataset_source"] == expected
    assert tags["dataset_hash"] == "7ccf2d143be2"


@pytest.mark.parametrize("contents", ["invalid: [", "outs: []", "outs: [{md5: invalid}]"])
def test_collect_handles_malformed_dvc_pointer(tmp_path, contents):
    (tmp_path / "person-v3.dvc").write_text(contents)
    assert collect(tmp_path / "person-v3", tmp_path)["dataset_hash"] == "unknown"


def test_file_sha256_reads_complete_file_and_handles_missing_file(tmp_path: Path):
    path = tmp_path / "weights.pt"
    payload = b"weights" * 200000
    path.write_bytes(payload)

    assert file_sha256(path) == hashlib.sha256(payload).hexdigest()
    assert file_sha256(tmp_path / "missing.pt") is None


def test_reads_installed_libreyolo_version():
    assert libreyolo_version() == version("libreyolo")


def test_reads_installed_torch_version():
    assert torch_version() == version("torch")


def test_source_run_id_reads_the_run_that_owns_the_weights(tmp_path, caplog):
    run_dir = tmp_path / "run-004"
    (run_dir / "weights").mkdir(parents=True)
    weights = run_dir / "weights" / "last.pt"
    assert source_run_id(weights) is None

    (run_dir / "run.json").write_text('{"run_id": "source-id"}', encoding="utf-8")
    assert source_run_id(weights) == "source-id"
    assert source_run_id(weights.parent / "checkpoint/epoch_10.pt") == "source-id"
    assert source_run_id(tmp_path / "LibreYOLO9s.pt") is None

    (run_dir / "run.json").write_text("{broken", encoding="utf-8")
    with caplog.at_level("WARNING"):
        assert source_run_id(weights) is None
    assert "가중치 출처의 실행 기록" in caplog.text


@pytest.mark.parametrize("name", ["person-2split", "person-2split-v2"])
def test_train_val_dataset_digest_tracks_annotations(tmp_path, name):
    dataset = tmp_path / name
    ann = dataset / "annotations"
    ann.mkdir(parents=True)
    (dataset / "manifest.csv").write_text("split,file_name")
    (ann / "train.json").write_text("{}")
    (ann / "val.json").write_text("{}")
    before = collect(dataset, tmp_path)["dataset_hash"]
    assert before != "unknown"
    (ann / "val.json").write_text('{"images":[]}')
    assert collect(dataset, tmp_path)["dataset_hash"] != before
