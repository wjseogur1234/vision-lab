"""data.validate 단위 테스트 (TASK-01, DV-1~DV-9)."""

import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from data.validate import validate_dataset


def _make_fake_dataset(root: Path, *, corrupt_image: bool = False, cross_dup: bool = False) -> Path:
    ds = root / "fake-ds"
    img_dir = ds / "images"
    ann_dir = ds / "annotations"
    img_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)

    # 3 images: train(2), val(1), test(1)
    files = {
        "train_pos.jpg": (100, 80, (10, 20, 30)),
        "train_neg.jpg": (100, 80, (40, 50, 60)),
        "val_pos.jpg": (100, 80, (10, 20, 30) if cross_dup else (70, 80, 90)),
        "test_pos.jpg": (100, 80, (100, 110, 120)),
    }
    for name, (w, h, color) in files.items():
        path = img_dir / name
        if corrupt_image and name == "val_pos.jpg":
            path.write_bytes(b"not-a-valid-jpeg")
        else:
            Image.new("RGB", (w, h), color).save(path, "JPEG")

    train_doc = {
        "images": [
            {"id": 1, "file_name": "train_pos.jpg", "width": 100, "height": 80},
            {"id": 2, "file_name": "train_neg.jpg", "width": 100, "height": 80},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 30], "area": 600, "iscrowd": 0},
        ],
        "categories": [{"id": 1, "name": "person"}],
    }
    val_doc = {
        "images": [{"id": 1, "file_name": "val_pos.jpg", "width": 100, "height": 80}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [5, 5, 40, 40], "area": 1600, "iscrowd": 0},
        ],
        "categories": [{"id": 1, "name": "person"}],
    }
    test_doc = {
        "images": [{"id": 1, "file_name": "test_pos.jpg", "width": 100, "height": 80}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 15, 15], "area": 225, "iscrowd": 0},
        ],
        "categories": [{"id": 1, "name": "person"}],
    }
    for name, doc in (("train", train_doc), ("val", val_doc), ("test", test_doc)):
        (ann_dir / f"{name}.json").write_text(json.dumps(doc), encoding="utf-8")

    with (ds / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["file_name", "split", "location", "camera", "video_id", "num_persons"],
        )
        writer.writeheader()
        writer.writerow({"file_name": "train_pos.jpg", "split": "train", "location": "locA", "camera": "SC01", "video_id": "", "num_persons": 1})
        writer.writerow({"file_name": "train_neg.jpg", "split": "train", "location": "locA", "camera": "SC01", "video_id": "", "num_persons": 0})
        writer.writerow({"file_name": "val_pos.jpg", "split": "val", "location": "locB", "camera": "SC02", "video_id": "", "num_persons": 1})
        writer.writerow({"file_name": "test_pos.jpg", "split": "test", "location": "locC", "camera": "SC03", "video_id": "", "num_persons": 1})

    return ds


def test_validate_clean_dataset(tmp_path: Path):
    ds = _make_fake_dataset(tmp_path)
    out = tmp_path / "val_out"
    report = validate_dataset(ds, out, workers=2)
    assert report["checks"]["passed_critical"] is True
    assert report["checks"]["total_issues"] == 0
    assert (out / "report.json").is_file()
    assert (out / "issues.csv").is_file()
    assert (out / "stats" / "presence.csv").is_file()
    assert (out / "stats" / "objects_per_image.csv").is_file()
    assert (out / "stats" / "size_distribution.csv").is_file()
    assert report["samples"] == []
    assert not list(out.rglob("*.jpg"))

    with pytest.raises(FileExistsError):
        validate_dataset(ds, out, overwrite=False)


def test_validate_default_preserves_review_files(tmp_path: Path):
    ds = _make_fake_dataset(tmp_path)
    out = tmp_path / "report"
    audit = out / "train-review-v1" / "delta.csv"
    audit.parent.mkdir(parents=True)
    audit.write_text("keep")
    report = validate_dataset(ds, out, overwrite=True)
    assert audit.read_text() == "keep"
    assert report["samples"] == []
    assert not (out / "samples").exists()
    assert (out / "report.json").is_file()


def test_validate_overwrite_replaces_generated_files(tmp_path: Path):
    out = tmp_path / "report"
    validate_dataset(_make_fake_dataset(tmp_path / "clean"), out, workers=1)
    audit = out / "train-review-v1" / "delta.csv"
    audit.parent.mkdir()
    audit.write_text("keep")
    stale = out / "stats" / "old.csv"
    stale.write_text("old")

    report = validate_dataset(
        _make_fake_dataset(tmp_path / "corrupt", corrupt_image=True), out, overwrite=True, workers=1
    )

    saved = json.loads((out / "report.json").read_text())
    assert saved["checks"]["passed_critical"] is False
    assert saved == report
    assert "corrupt_image" in (out / "issues.csv").read_text()
    assert audit.read_text() == "keep"
    assert not stale.exists()
    assert (out / "stats" / "presence.csv").is_file()


def test_validate_detects_corrupt_and_cross_split_duplicates(tmp_path: Path):
    ds_corrupt = _make_fake_dataset(tmp_path / "c", corrupt_image=True)
    rep_c = validate_dataset(ds_corrupt, tmp_path / "out_c", workers=1)
    assert rep_c["checks"]["passed_critical"] is False
    assert rep_c["checks"]["issue_counts"]["corrupt_image"] == 1

    ds_dup = _make_fake_dataset(tmp_path / "d", cross_dup=True)
    rep_d = validate_dataset(ds_dup, tmp_path / "out_d", workers=1)
    assert rep_d["checks"]["passed_critical"] is False
    assert rep_d["checks"]["duplicate_content_groups_cross_split"] == 1
