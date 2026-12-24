import csv
import hashlib
import json

import pytest
import yaml
from PIL import Image

from data.resize import resize_dataset, scale_document, target_size


def test_target_size_keeps_ratio_and_never_enlarges():
    assert target_size(1920, 1080, 640) == (640, 360)
    assert target_size(1280, 720, 640) == (640, 360)
    assert target_size(300, 200, 640) == (300, 200)
    assert target_size(320, 240, 640) == (320, 240)


def test_scale_document_scales_boxes_and_rejects_size_mismatch():
    document = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 1920, "height": 1080}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                         "bbox": [300, 150, 90, 60], "area": 5400, "iscrowd": 0}],
        "categories": [{"id": 1, "name": "person"}],
    }
    scaled = scale_document(document, {"a.jpg": ((1920, 1080), (640, 360))})
    assert scaled["images"][0] == {"id": 1, "file_name": "a.jpg", "width": 640, "height": 360}
    assert scaled["annotations"][0]["bbox"] == [100.0, 50.0, 30.0, 20.0]
    assert scaled["annotations"][0]["area"] == 600.0
    assert document["images"][0]["width"] == 1920
    with pytest.raises(ValueError):
        scale_document(document, {"a.jpg": ((1280, 720), (640, 360))})


def test_resize_dataset_writes_new_dataset_and_keeps_source(tmp_path):
    source = tmp_path / "src"
    (source / "images" / "d").mkdir(parents=True)
    (source / "annotations").mkdir()
    Image.new("RGB", (1920, 1080), "red").save(source / "images" / "d" / "a.jpg")
    original = (source / "images" / "d" / "a.jpg").read_bytes()
    document = {
        "images": [{"id": 1, "file_name": "d/a.jpg", "width": 1920, "height": 1080}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                         "bbox": [30, 30, 300, 600], "area": 180000, "iscrowd": 0}],
        "categories": [{"id": 1, "name": "person"}],
    }
    for split in ("train", "val", "test"):
        (source / "annotations" / f"{split}.json").write_text(json.dumps(document))
    (source / "manifest.csv").write_text(
        "file_name,split,width,height,sample_id,image_sha256\n"
        f"d/a.jpg,train,1920,1080,stable,{hashlib.sha256(original).hexdigest()}\n"
    )
    (source / "issues.csv").write_text("file_name,issue,detail\n")
    (source / "metadata.yaml").write_text("name: src\ncreated: x\ncommand: build\n")

    dest = tmp_path / "dst"
    metadata = resize_dataset(source, dest, 640, 90, workers=1)

    with Image.open(dest / "images" / "d" / "a.jpg") as image:
        assert image.size == (640, 360)
    train = json.loads((dest / "annotations" / "train.json").read_text())
    assert train["annotations"][0]["bbox"] == [10.0, 10.0, 100.0, 200.0]
    with (dest / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert (rows[0]["width"], rows[0]["height"]) == ("640", "360")
    assert rows[0]["sample_id"] == "stable"
    assert rows[0]["image_sha256"] == hashlib.sha256((dest / "images/d/a.jpg").read_bytes()).hexdigest()
    assert metadata["manifest_sha256"] == hashlib.sha256((dest / "manifest.csv").read_bytes()).hexdigest()
    saved = yaml.safe_load((dest / "metadata.yaml").read_text())
    assert saved["name"] == "dst" and saved["resized_from"]["name"] == "src"
    assert metadata["resized_from"]["max_side"] == 640
    assert (source / "images" / "d" / "a.jpg").read_bytes() == original
    assert not (tmp_path / "dst.tmp").exists()
    with pytest.raises(FileExistsError):
        resize_dataset(source, dest, 640, 90, workers=1)


@pytest.mark.parametrize("target", ["source", "source/nested", ".", "alias"])
def test_resize_rejects_overlapping_paths_before_writing(tmp_path, target):
    source = tmp_path / "source"
    source.mkdir()
    (tmp_path / "alias").symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="원본과 출력"):
        resize_dataset(source, tmp_path / target, 640, 90, workers=1, overwrite=True)
    assert list(source.iterdir()) == []


def test_resize_rejects_source_as_temporary_directory(tmp_path):
    source = tmp_path / "output.tmp"
    source.mkdir()
    with pytest.raises(ValueError, match="원본과 출력"):
        resize_dataset(source, tmp_path / "output", 640, 90, workers=1)
    assert source.is_dir()
