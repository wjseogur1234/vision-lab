"""data.metadata 단위 테스트 (TASK-05, MD-1~MD-6)."""

import csv
import json
from pathlib import Path

import pytest

from data.dataset_input import read_dataset_inputs
from data.metadata import build_metadata, verify_metadata_inputs
from utils.file_io import sha256_file


def _make_dataset(root: Path) -> Path:
    ds = root / "ds"
    (ds / "annotations").mkdir(parents=True)
    train_doc = {
        "images": [
            {"id": 1, "file_name": "101.dir/a.jpg", "width": 640, "height": 360},
            {"id": 2, "file_name": "110.dir/b.jpg", "width": 640, "height": 360},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0.5, 10.0, 20.0, 20.0], "area": 400.0, "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [100.0, 100.0, 50.0, 50.0], "area": 2500.0, "iscrowd": 0},
        ],
        "categories": [{"id": 1, "name": "person"}],
    }
    empty_doc = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "person"}]}
    (ds / "annotations" / "train.json").write_text(json.dumps(train_doc), encoding="utf-8")
    (ds / "annotations" / "val.json").write_text(json.dumps(empty_doc), encoding="utf-8")
    (ds / "annotations" / "test.json").write_text(json.dumps(empty_doc), encoding="utf-8")

    with (ds / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = [
            "file_name",
            "split",
            "location",
            "camera",
            "weather",
            "time_of_day",
            "width",
            "height",
            "num_persons",
            "source",
            "video_id",
            "media_type",
            "label_file",
            "label_image_id",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "file_name": "101.dir/a.jpg",
                "split": "train",
                "location": "장소1",
                "camera": "SC001",
                "weather": "Sunny",
                "time_of_day": "dawn",
                "width": 640,
                "height": 360,
                "num_persons": 2,
                "source": "101",
                "video_id": "",
                "media_type": "image",
                "label_file": "",
                "label_image_id": "",
            }
        )
        writer.writerow(
            {
                "file_name": "110.dir/b.jpg",
                "split": "train",
                "location": "",
                "camera": "",
                "weather": "",
                "time_of_day": "",
                "width": 640,
                "height": 360,
                "num_persons": 0,
                "source": "110",
                "video_id": "2020_11_16_13_05_driveway_walk_sun_B_8",
                "media_type": "image",
                "label_file": "",
                "label_image_id": "",
            }
        )
    return ds


def test_metadata_rejects_orphan_annotation_before_overwrite(tmp_path: Path):
    ds = _make_dataset(tmp_path)
    (ds / "metadata.yaml").write_text("", encoding="utf-8")
    out = tmp_path / "meta"
    build = build_metadata(ds, out, enrich_raw_meta=False)
    assert build["dataset"] == ds.name
    original = (out / "objects.csv").read_bytes()

    labels = ds / "annotations" / "train.json"
    doc = json.loads(labels.read_text(encoding="utf-8"))
    doc["annotations"][0]["image_id"] = 999
    labels.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="missing=1, extra=0"):
        build_metadata(ds, out, enrich_raw_meta=False, overwrite=True)
    assert (out / "objects.csv").read_bytes() == original


def test_build_metadata_and_hash_verification(tmp_path: Path):
    ds = _make_dataset(tmp_path)
    out = tmp_path / "meta"
    build = build_metadata(ds, out, raw_dir=tmp_path / "no-raw", enrich_raw_meta=True)
    assert build["schema_version"] == 1
    assert build["raw_meta"] == "not_accessible"
    assert build["counts"]["total_images"] == 2
    assert build["counts"]["total_objects"] == 2

    with (out / "images.csv").open(encoding="utf-8", newline="") as stream:
        rows = {r["file_name"]: r for r in csv.DictReader(stream)}
    assert rows["101.dir/a.jpg"]["camera_kind"] == "SC"
    assert rows["101.dir/a.jpg"]["density"] == "multiple"
    assert rows["101.dir/a.jpg"]["crosswalk"] == "unknown"
    assert rows["110.dir/b.jpg"]["weather"] == "missing"
    assert rows["110.dir/b.jpg"]["capture_group"] == "2020_11_16_13_05"
    assert rows["110.dir/b.jpg"]["presence"] == "negative"

    with (out / "objects.csv").open(encoding="utf-8", newline="") as stream:
        objs = list(csv.DictReader(stream))
    assert objs[0]["size_bucket"] == "small"
    assert objs[0]["touches_border"] == "true"
    assert objs[1]["size_bucket"] == "medium"
    assert objs[1]["touches_border"] == "false"

    verify_metadata_inputs(out, ds)

    # 입력 변경 시 해시 불일치 탐지 (MD-5)
    (ds / "manifest.csv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="해시 불일치"):
        verify_metadata_inputs(out, ds)


def test_dataset_inputs_preserve_duplicate_manifest_rows_and_optional_hash(tmp_path):
    ds = tmp_path / "dataset"
    (ds / "annotations").mkdir(parents=True)
    annotation = ds / "annotations/train.json"
    annotation.write_text('{"images": []}', encoding="utf-8")
    documents, rows, hashes = read_dataset_inputs(ds, ["train"])
    assert documents == {"train": {"images": []}}
    assert rows == []
    assert hashes == {"annotations/train.json": sha256_file(annotation, 12)}

    manifest = ds / "manifest.csv"
    manifest.write_text("split,file_name\ntrain,a.jpg\ntrain,a.jpg\n", encoding="utf-8")
    _, rows, hashes = read_dataset_inputs(ds, ["train"])
    assert rows == [{"split": "train", "file_name": "a.jpg"}] * 2
    assert hashes["manifest.csv"] == sha256_file(manifest, 12)
