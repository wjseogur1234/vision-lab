import csv
import json
from pathlib import Path

import pytest
import yaml

from data.build_coco import (
    clip_box,
    coco_document,
    collect,
    dataset_layout,
    free_name,
    load_splits,
    prepare,
    select,
    write_config,
    write_dataset,
)


def test_free_name_increments_version_across_output_and_config(tmp_path: Path):
    out_dir = tmp_path / "processed"
    cfg_dir = tmp_path / "configs"
    out_dir.mkdir()
    cfg_dir.mkdir()

    assert free_name("ped", out_dir, cfg_dir) == "ped"

    (out_dir / "ped").mkdir()
    assert free_name("ped", out_dir, cfg_dir) == "ped-v2"

    (cfg_dir / "ped-v2.yaml").write_text("", encoding="utf-8")
    assert free_name("ped", out_dir, cfg_dir) == "ped-v3"
    assert free_name("ped-v2", out_dir, cfg_dir) == "ped-v3"


def test_load_splits_detects_duplicate_location():
    split_names, split_of = load_splits({"splits": {"train": ["A"], "val": ["B"]}})
    assert split_names == ["train", "val"]
    assert split_of == {"A": "train", "B": "val"}

    with pytest.raises(ValueError):
        load_splits({"splits": {"train": ["A"], "val": ["A"]}})


def test_clip_box_sorts_and_clamps_coordinates():
    assert clip_box([120, 80, 20, 10], width=100, height=50) == [20.0, 10.0, 80.0, 40.0]
    assert clip_box([-10, -5, 10, 15], width=100, height=50) == [0.0, 0.0, 10.0, 15.0]
    out_of_bounds = clip_box([150, 10, 200, 20], width=100, height=50)
    assert out_of_bounds[2] <= 0


def test_collect_select_write_dataset_and_config(tmp_path: Path):
    dataset_root = tmp_path / "raw" / "101.cctv"
    label_rel = "labels/locA.json"
    label_path = dataset_root / label_rel
    label_path.parent.mkdir(parents=True)
    label_payload = {
        "annotations": [
            {
                "image_id": 1,
                "category_id": [7, 7, 6],
                "bbox": [[10, 20, 50, 80], [200, 10, 250, 20], [5, 5, 15, 15]],
            },
            {"image_id": 2, "category_id": [6], "bbox": [[1, 1, 10, 10]]},
            {"image_id": 3, "category_id": [7], "bbox": [[0, 0, 20, 30]]},
        ]
    }
    label_path.write_text(json.dumps(label_payload), encoding="utf-8")

    manifest = tmp_path / "manifest.csv"
    manifest_rows = [
        {
            "file_name": "img1.jpg",
            "label_file": label_rel,
            "label_image_id": "1",
            "match_status": "matched",
            "location": "LocA",
            "camera": "BC01",
            "weather": "sunny",
            "time_of_day": "day",
            "width": "100",
            "height": "100",
            "source_split": "1.Training",
        },
        {
            "file_name": "img2.jpg",
            "label_file": label_rel,
            "label_image_id": "2",
            "match_status": "matched",
            "location": "LocA",
            "camera": "BC01",
            "weather": "sunny",
            "time_of_day": "day",
            "width": "100",
            "height": "100",
            "source_split": "1.Training",
        },
        {
            "file_name": "img3.jpg",
            "label_file": label_rel,
            "label_image_id": "3",
            "match_status": "matched",
            "location": "UnknownLoc",
            "camera": "BC01",
            "weather": "sunny",
            "time_of_day": "day",
            "width": "100",
            "height": "100",
            "source_split": "1.Training",
        },
        {
            "file_name": "",
            "label_file": label_rel,
            "label_image_id": "4",
            "match_status": "missing_media",
            "location": "LocA",
            "camera": "BC01",
            "weather": "sunny",
            "time_of_day": "day",
            "width": "",
            "height": "",
            "source_split": "1.Training",
        },
    ]
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    items, issues = collect(
        manifest=manifest,
        dataset_root=dataset_root,
        dataset_folder="101.cctv",
        split_names=["train"],
        split_of={"LocA": "train"},
        source_category=7,
    )

    assert len(items["train"]["person"]) == 1
    assert len(items["train"]["background"]) == 1
    assert sorted(issue[1] for issue in issues) == [
        "empty_box",
        "missing_media",
        "unassigned_location",
    ]

    selected = select(items, ["train"], background_ratio=0.5, fraction=1.0, seed=0)
    assert len(selected["train"]) == 2

    doc = coco_document(selected["train"], "person")
    assert doc["categories"] == [{"id": 1, "name": "person"}]
    assert len(doc["images"]) == 2
    assert len(doc["annotations"]) == 1
    assert doc["annotations"][0]["bbox"] == [10.0, 20.0, 40.0, 60.0]
    assert doc["annotations"][0]["area"] == 2400.0

    dest = tmp_path / "processed" / "ped-v1"
    meta = write_dataset(
        destination=dest,
        selected=selected,
        issues=issues,
        split_names=["train"],
        class_name="person",
        manifest_fields=["file_name", "split", "num_persons"],
        issue_fields=["file_name", "issue", "detail"],
        provenance={"seed": 0},
        overwrite=False,
    )
    assert meta["summary"]["train"] == {"images": 2, "background_images": 1, "boxes": 1}
    assert (dest / "annotations" / "train.json").is_file()
    assert (dest / "metadata.yaml").is_file()

    with pytest.raises(FileExistsError):
        write_dataset(
            destination=dest,
            selected=selected,
            issues=issues,
            split_names=["train"],
            class_name="person",
            manifest_fields=["file_name", "split", "num_persons"],
            issue_fields=["file_name", "issue", "detail"],
            provenance={"seed": 0},
            overwrite=False,
        )

    cfg_path = tmp_path / "configs" / "ped-v1.yaml"
    write_config(cfg_path, dest, tmp_path / "raw", ["train"], "person")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["annotations"] == {"train": "annotations/train.json"}
    assert cfg["names"] == {0: "person"}
    assert cfg_path.read_text(encoding="utf-8").startswith("# scripts/data/build_coco.py가 만든다.")
    write_config(cfg_path, dest, tmp_path / "raw", ["train"], "person", generator="scripts/x.py")
    assert cfg_path.read_text(encoding="utf-8").startswith("# scripts/x.py가 만든다.")


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_prepare_single_source_returns_selected_and_provenance(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    dataset_root = raw_dir / "101.sample"
    label_path = dataset_root / "labels" / "locA.json"
    label_path.parent.mkdir(parents=True)
    label_path.write_text(
        json.dumps({"annotations": [{"image_id": 1, "category_id": [7], "bbox": [[0, 0, 20, 30]]}]}),
        encoding="utf-8",
    )
    manifest = tmp_path / "101.csv"
    _write_csv(
        manifest,
        [
            {
                "file_name": "img1.jpg",
                "label_file": "labels/locA.json",
                "label_image_id": "1",
                "match_status": "matched",
                "location": "LocA",
                "width": "100",
                "height": "100",
            }
        ],
    )
    split_plan = {"splits": {"train": ["LocA"]}}
    split_names, split_of = load_splits(split_plan)

    selected, issues, provenance = prepare(
        split_plan,
        split_names,
        split_of,
        manifest,
        raw_dir,
        "101.sample",
        7,
        0.1,
        1.0,
        0,
    )

    assert len(selected["train"]) == 1
    assert issues == []
    assert provenance == {
        "dataset_folder": "101.sample",
        "source_manifest": str(manifest),
        "source_category": 7,
    }


def test_prepare_combined_source_and_validation_errors(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    cctv_root = raw_dir / "101.sample"
    (cctv_root / "labels").mkdir(parents=True)
    (cctv_root / "labels" / "locA.json").write_text(
        json.dumps({"annotations": [{"image_id": 1, "category_id": [7], "bbox": [[0, 0, 20, 30]]}]}),
        encoding="utf-8",
    )
    manifest101 = tmp_path / "101.csv"
    _write_csv(
        manifest101,
        [
            {
                "file_name": "img1.jpg",
                "label_file": "labels/locA.json",
                "label_image_id": "1",
                "match_status": "matched",
                "location": "LocA",
                "width": "100",
                "height": "100",
            }
        ],
    )

    zone_root = raw_dir / "110.sample"
    video_id = "2020_11_05_13_02_walk_A"
    xml_rel = f"labels/{video_id}_00001.xml"
    (zone_root / "labels").mkdir(parents=True)
    (zone_root / xml_rel).write_text(
        "<annotation><object><name>person</name><bndbox>"
        "<xmin>5</xmin><ymin>10</ymin><xmax>25</xmax><ymax>50</ymax>"
        "</bndbox></object></annotation>",
        encoding="utf-8",
    )
    frames_root = tmp_path / "processed"
    frame_file = frames_root / "aihub110-frames" / "fall_down_3" / video_id / f"{video_id}_00001.jpg"
    frame_file.parent.mkdir(parents=True)
    frame_file.write_bytes(b"jpg")

    manifest110 = tmp_path / "110.csv"
    _write_csv(
        manifest110,
        [
            {
                "media_type": "video_frame",
                "match_status": "matched",
                "action": "fall_down_3",
                "video_id": video_id,
                "file_name": f"clip/{video_id}.mp4",
                "label_file": xml_rel,
                "label_image_id": "1",
                "width": "100",
                "height": "100",
            }
        ],
    )

    split_plan = {
        "source_manifest": str(manifest101),
        "splits": {"train": ["LocA"]},
        "child_zone": {
            "source_manifest": str(manifest110),
            "dataset_folder": "110.sample",
            "frames_per_video": 1,
            "frames_folder": "aihub110-frames",
            "splits": {"train": ["2020_11_05_13_02"]},
        },
    }
    split_names, split_of = load_splits(split_plan)

    selected, issues, provenance = prepare(
        split_plan,
        split_names,
        split_of,
        manifest101,
        raw_dir,
        "101.sample",
        7,
        0.1,
        1.0,
        0,
        frames_root=frames_root,
    )

    assert len(selected["train"]) == 2
    assert issues == []
    assert provenance["frames_folder"] == "aihub110-frames"
    assert provenance["dataset_folder"] == ["101.sample", "110.sample"]
    assert set(provenance["source_summary"]) == {"101", "110"}

    with pytest.raises(ValueError, match="101 manifest"):
        prepare(
            split_plan,
            split_names,
            split_of,
            tmp_path / "other.csv",
            raw_dir,
            "101.sample",
            7,
            0.1,
            1.0,
            0,
            frames_root=frames_root,
        )

    wrong_splits = {
        **split_plan,
        "child_zone": {**split_plan["child_zone"], "splits": {"val": ["2020_11_05_13_02"]}},
    }
    with pytest.raises(ValueError, match="분할 이름"):
        prepare(
            wrong_splits,
            split_names,
            split_of,
            manifest101,
            raw_dir,
            "101.sample",
            7,
            0.1,
            1.0,
            0,
            frames_root=frames_root,
        )

    with pytest.raises(ValueError, match="frames_root"):
        prepare(
            split_plan,
            split_names,
            split_of,
            manifest101,
            raw_dir,
            "101.sample",
            7,
            0.1,
            1.0,
            0,
        )


def test_dataset_layout_adds_source_columns_and_image_links(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    frames_root = tmp_path / "processed"
    destination = frames_root / "mixed"
    manifest_fields = ["file_name"]
    issue_fields = ["file_name", "issue"]

    single = dataset_layout(
        {"splits": {}}, {"dataset_folder": "101.sample"}, raw_dir, frames_root, destination,
        manifest_fields, issue_fields,
    )
    assert single == (["file_name"], ["file_name", "issue"], [], raw_dir)

    folders = ["101.sample", "110.sample"]
    combined = dataset_layout(
        {"child_zone": {}}, {"dataset_folder": folders}, raw_dir, frames_root, destination,
        manifest_fields, issue_fields,
    )
    assert combined == (
        ["file_name", "source", "video_id"], ["file_name", "issue", "source"], [], raw_dir,
    )

    fields, issues, sources, image_root = dataset_layout(
        {"child_zone": {}}, {"dataset_folder": folders, "frames_folder": "aihub110-frames"},
        raw_dir, frames_root, destination, manifest_fields, issue_fields,
    )
    assert fields == ["file_name", "source", "video_id", "media_type", "source_clip", "mp4_index"]
    assert issues == ["file_name", "issue", "source"]
    assert sources == [raw_dir / "101.sample", raw_dir / "110.sample", frames_root / "aihub110-frames"]
    assert image_root == destination / "images"
    assert manifest_fields == ["file_name"]
    assert issue_fields == ["file_name", "issue"]
