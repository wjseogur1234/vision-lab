from pathlib import Path

import pytest
import yaml

from training.checks import check_dataset


def _make_valid_setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    dataset_dir = tmp_path / "processed" / "ped-v2"
    (dataset_dir / "annotations").mkdir(parents=True)
    for split in ("train", "val"):
        (dataset_dir / "annotations" / f"{split}.json").write_text("{}", encoding="utf-8")

    target_dir = tmp_path / "external" / "101.cctv"
    target_dir.mkdir(parents=True)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / ".gitkeep").write_text("", encoding="utf-8")
    (raw_dir / "101.cctv").symlink_to(target_dir)

    data_yaml = tmp_path / "ped-v2.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": dataset_dir.as_posix(),
                "annotations": {"train": "annotations/train.json", "val": "annotations/val.json"},
            }
        ),
        encoding="utf-8",
    )
    return data_yaml, raw_dir, dataset_dir


def test_check_dataset_returns_dataset_dir_when_valid(tmp_path: Path):
    data_yaml, raw_dir, dataset_dir = _make_valid_setup(tmp_path)
    assert check_dataset(data_yaml, raw_dir) == dataset_dir


def test_check_dataset_rejects_missing_yaml(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        check_dataset(tmp_path / "missing.yaml", tmp_path)


def test_check_dataset_rejects_missing_annotation(tmp_path: Path):
    data_yaml, raw_dir, dataset_dir = _make_valid_setup(tmp_path)
    (dataset_dir / "annotations" / "val.json").unlink()
    with pytest.raises(FileNotFoundError):
        check_dataset(data_yaml, raw_dir)


def test_check_dataset_rejects_non_symlink_in_raw_dir(tmp_path: Path):
    data_yaml, raw_dir, _ = _make_valid_setup(tmp_path)
    (raw_dir / "direct-dir").mkdir()
    with pytest.raises(ValueError, match="심볼릭 링크"):
        check_dataset(data_yaml, raw_dir)


def test_check_dataset_rejects_broken_symlink(tmp_path: Path):
    data_yaml, raw_dir, _ = _make_valid_setup(tmp_path)
    (raw_dir / "broken").symlink_to(tmp_path / "does-not-exist")
    with pytest.raises(FileNotFoundError, match="링크 대상"):
        check_dataset(data_yaml, raw_dir)


def test_check_dataset_rejects_empty_raw_dir(tmp_path: Path):
    data_yaml, raw_dir, _ = _make_valid_setup(tmp_path)
    (raw_dir / "101.cctv").unlink()
    with pytest.raises(FileNotFoundError):
        check_dataset(data_yaml, raw_dir)
