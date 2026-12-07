import csv
import json
import logging
from pathlib import Path

import pytest
from PIL import Image

from data.raw_manifest import (
    bbox_labels,
    find_dataset_root,
    manifest_rows,
    recover_child_media,
    voc_label,
    write_manifest,
)


def _save_jpg(path: Path, size: tuple[int, int] = (160, 90)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size).save(path, format="JPEG")


def test_bbox_labels_parses_persons_and_metadata(tmp_path: Path):
    label_path = tmp_path / "LocA" / "BC01" / "labels.json"
    label_path.parent.mkdir(parents=True)
    payload = {
        "meta": [{"id": 1, "weather": " Sunny ", "time_space": "오전"}],
        "images": [
            {"id": 10, "file_name": r"dir\IMG_001.JPG", "meta_id": 1},
            {"id": 11, "file_name": "IMG_002.jpg", "meta_id": 99},
        ],
        "annotations": [
            {"image_id": 10, "category_id": [7, 6, 7], "bbox": [[0, 0, 10, 10]] * 3},
            {"image_id": 11, "category_id": [1], "bbox": [[0, 0, 5, 5]]},
        ],
    }
    label_path.write_text(json.dumps(payload), encoding="utf-8-sig")

    items = list(bbox_labels(label_path, {"오전": "morning"}))

    assert len(items) == 2
    key0, label0 = items[0]
    assert key0 == ("loca", "bc01", "img_001.jpg")
    assert label0.metadata == {
        "label_image_id": 10,
        "location": "LocA",
        "camera": "BC01",
        "weather": "sunny",
        "time_of_day": "morning",
        "num_persons": 2,
    }
    key1, label1 = items[1]
    assert key1 == ("loca", "bc01", "img_002.jpg")
    assert label1.metadata["weather"] == "unknown"
    assert label1.metadata["time_of_day"] == "unknown"
    assert label1.metadata["num_persons"] == 0


def test_bbox_labels_logs_unknown_time_space_once_per_file(tmp_path: Path, caplog):
    label_path = tmp_path / "LocA" / "BC01" / "labels.json"
    label_path.parent.mkdir(parents=True)
    payload = {
        "meta": [{"id": 1, "weather": "sunny", "time_space": "야간"}],
        "images": [
            {"id": 1, "file_name": "a.jpg", "meta_id": 1},
            {"id": 2, "file_name": "b.jpg", "meta_id": 1},
        ],
        "annotations": [],
    }
    label_path.write_text(json.dumps(payload), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="data.raw_manifest"):
        items = list(bbox_labels(label_path, {"낮": "day"}))

    assert [label.metadata["time_of_day"] for _, label in items] == ["unknown", "unknown"]
    warnings = [rec.message for rec in caplog.records if "야간" in rec.message]
    assert len(warnings) == 1


def test_voc_label_counts_person_case_insensitively(tmp_path: Path):
    xml_path = tmp_path / "driveway_walk" / "vid01" / "frame001.xml"
    xml_path.parent.mkdir(parents=True)
    xml_path.write_text(
        "<annotation>"
        "<object><name>Person</name></object>"
        "<object><name>car</name></object>"
        "<object><name> person </name></object>"
        "</annotation>",
        encoding="utf-8",
    )

    label = voc_label(xml_path)

    assert label.path == xml_path
    assert label.metadata == {"action": "driveway_walk", "video_id": "vid01", "num_persons": 2}


def test_write_manifest_handles_match_statuses(tmp_path: Path):
    root = tmp_path / "101.sample"
    split_dir = root / "01.데이터" / "1.Training" / "교통안전(Bbox)"
    _save_jpg(split_dir / "원천데이터" / "LocA" / "BC01" / "a.jpg", (320, 240))
    _save_jpg(split_dir / "원천데이터" / "LocA" / "BC01" / "only_img.jpg", (320, 240))
    _save_jpg(split_dir / "원천데이터" / "LocA" / "BC01" / "dup.jpg", (320, 240))

    label_path = split_dir / "라벨링데이터" / "LocA" / "BC01" / "ann.json"
    label_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": [{"id": 1, "weather": "sunny", "time_space": "낮"}],
        "images": [
            {"id": 1, "file_name": "a.jpg", "meta_id": 1},
            {"id": 2, "file_name": "missing.jpg", "meta_id": 1},
            {"id": 3, "file_name": "dup.jpg", "meta_id": 1},
            {"id": 4, "file_name": "dup.jpg", "meta_id": 1},
        ],
        "annotations": [{"image_id": 1, "category_id": [7], "bbox": [[1, 2, 10, 20]]}],
    }
    label_path.write_text(json.dumps(payload), encoding="utf-8")

    fields = [
        "source_split",
        "batch",
        "media_type",
        "file_name",
        "label_file",
        "label_image_id",
        "match_status",
        "location",
        "camera",
        "action",
        "video_id",
        "weather",
        "time_of_day",
        "width",
        "height",
        "num_persons",
    ]
    dest = tmp_path / "out" / "manifest.csv"
    counts = write_manifest(root, "101", dest, fields, [".jpg"], {"낮": "day"})

    assert counts["matched"] == 1
    assert counts["missing_label"] == 1
    assert counts["missing_media"] == 1
    assert counts["ambiguous"] == 3

    with dest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    matched = next(row for row in rows if row["match_status"] == "matched")
    assert matched["width"] == "320"
    assert matched["height"] == "240"
    assert matched["num_persons"] == "1"


def test_find_dataset_root_requires_unique_match(tmp_path: Path):
    with pytest.raises(ValueError):
        find_dataset_root(tmp_path, "101")

    only = tmp_path / "101.cctv"
    only.mkdir()
    assert find_dataset_root(tmp_path, "101") == only

    (tmp_path / "101.duplicate").mkdir()
    with pytest.raises(ValueError):
        find_dataset_root(tmp_path, "101")


def test_110_matches_unique_filename_across_action_folders_only():
    group = ("train", "batch", "fall_down_3", "video")
    key = (*group, "video_00001")
    alias = ("train", "batch", "video", "video", "video_00001")
    other = (*group, "jay_walk_00002")
    media = {key: [Path("1.jpg")], other: [Path("2.jpg")]}
    labels = {alias: ["xml"], (*group, "video_00002"): ["xml"]}
    recovered, _ = recover_child_media(media, labels, {group: [Path("clip.mp4")]})
    assert media == {alias: [Path("1.jpg")], other: [Path("2.jpg")]}
    assert not recovered


def test_110_accepts_complete_unique_clip_and_excludes_conflicting_editions():
    group = ("train", "", "fall_down_3", "video")
    alias = ("train", "", "video", "video")
    labels = {(*alias, f"video_{n:05}"): ["xml"] for n in range(1, 301)}
    labels[(*alias, "video_00300.hash")] = ["extra"]
    clip = Path("clip.mp4")
    recovered, ambiguous = recover_child_media({}, labels, {group: [clip]})
    assert len(recovered) == 300 and not ambiguous
    assert recovered[(*alias, "video_00300")] == (clip, 300)
    second = ("train", "add", "fall_down_8", "video")
    recovered, ambiguous = recover_child_media({}, labels, {group: [clip], second: [Path("copy.mp4")]})
    assert not recovered and ambiguous == {"video"}
    del labels[(*alias, "video_00001")]
    assert not recover_child_media({}, labels, {group: [clip]})[0]


def test_110_manifest_references_direct_clip_and_actual_xml_name(tmp_path):
    batch = tmp_path / "01.데이터" / "1.Training"
    clip = batch / "원천데이터_add" / "1.cctv" / "clip" / "fall_down_3" / "Video_A.mp4"
    clip.parent.mkdir(parents=True)
    clip.touch()
    copy = clip.parent / "Video_A" / clip.name
    copy.parent.mkdir()
    copy.touch()
    labels = batch / "라벨링데이터_add" / "1.CCTV" / "fall_down_3" / "video_a"
    labels.mkdir(parents=True)
    for n in range(1, 301):
        (labels / f"Video_A_{n:05}.xml").write_text("<annotation><filename>wrong.jpg</filename></annotation>")
    (labels / "Video_A_00301.xml").write_text("<annotation/>")
    rows = list(manifest_rows(tmp_path, "110", [".jpg"], {}))
    assert len(rows) == 301
    assert all(r["media_type"] == "video_frame" and r["match_status"] == "matched"
               and r["file_name"] == clip.relative_to(tmp_path).as_posix() for r in rows[:300])
    assert rows[283]["label_image_id"] == 284
    assert rows[283]["label_file"].endswith("Video_A_00284.xml")
    assert rows[-1]["match_status"] == "missing_media"
