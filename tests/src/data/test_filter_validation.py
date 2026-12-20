"""기존 train을 유지하고 중복 영상과 촬영 묶음만 검증셋에서 제외한다."""

import pytest

from data.filter_validation import connected_videos, filter_dataset
from utils.file_io import (
    read_csv,
    read_json,
    read_yaml,
    sha256_file,
    write_csv,
    write_json,
    write_yaml,
)

TRAIN = "2020_11_16_14_40_b_5"
DIRECT = "2020_11_16_14_20_b_13"
SAME = "2020_11_16_14_20_b_4"
LINKED = "2020_11_16_14_00_b_12"
KEEP = "2020_11_17_14_00_b_12"


def test_capture_groups_propagate_even_when_pairs_are_reversed():
    videos = {TRAIN: "train", DIRECT: "val", SAME: "val", LINKED: "val", KEEP: "val"}
    pairs = [[LINKED, SAME], [DIRECT.upper(), TRAIN]]
    result = connected_videos(videos, pairs)
    assert result == {
        DIRECT: ("direct_train_video_match", TRAIN),
        SAME: ("connected_group_only", LINKED),
        LINKED: ("connected_group_only", SAME),
    }
    with pytest.raises(ValueError, match="중복 영상 쌍"):
        connected_videos(videos, [[TRAIN, "unknown"]])
    with pytest.raises(ValueError, match="촬영 묶음"):
        connected_videos({**videos, SAME: "train"}, pairs)


def test_filter_keeps_train_and_original_ids(tmp_path):
    original = tmp_path / "example"
    source = tmp_path / "example-2split"
    plan = tmp_path / "plan.yaml"
    policy = tmp_path / "duplicates.yaml"
    (source / "images").mkdir(parents=True)
    (source / "issues.csv").write_text("issue\n")
    splits = {"train": [TRAIN[:16]], "val": [DIRECT[:16], KEEP[:16]]}
    write_yaml(plan, {"child_zone": {"splits": splits, "summary": {}}})
    digest = sha256_file(plan)
    write_yaml(policy, {"parent_split_sha256": digest, "pairs": [[TRAIN, DIRECT]]})
    rows = [
        {"file_name": f"{i}.jpg", "video_id": v, "source": "110" if v else "101",
         "split": s, "num_persons": int(bool(v))}
        for i, (v, s) in enumerate([(TRAIN, "train"), (DIRECT, "test"), (KEEP, "val"), ("", "val")])
    ]
    write_csv(original / "manifest.csv", list(rows[0]), rows)
    rows[1]["split"] = "val"
    write_csv(source / "manifest.csv", list(rows[0]), rows)
    for split in splits:
        images = [{"id": i, "file_name": r["file_name"]} for i, r in enumerate(rows) if r["split"] == split]
        anns = [{"id": im["id"] + 10, "image_id": im["id"]} for im in images if im["id"] != 3]
        write_json(source / f"annotations/{split}.json", {"images": images, "annotations": anns})
    train = source / "annotations/train.json"
    write_json(original / "annotations/train.json", read_json(train))
    meta = {
        "parent_dataset": original.name, "summary": {"train": {"images": 1}},
        "splits_file": str(plan), "split_plan_sha256": digest,
        "manifest_sha256": sha256_file(source / "manifest.csv"),
    }
    write_yaml(source / "metadata.yaml", meta)
    before = sha256_file(source / "annotations/val.json")
    result = filter_dataset(source, tmp_path, policy, command="test")
    dest = tmp_path / result["name"]
    assert (dest / "annotations/train.json").read_bytes() == train.read_bytes()
    assert sha256_file(source / "annotations/val.json") == before
    assert (dest / "images").samefile(source / "images")
    val = read_json(dest / "annotations/val.json")
    assert [im["id"] for im in val["images"]] == [2, 3]
    assert val["annotations"] == [{"id": 12, "image_id": 2}]
    assert read_csv(dest / "exclusions.csv")[0]["original_split"] == "test"
    assert len(read_csv(dest / "manifest.csv")) == 3
    assert read_yaml(dest / "splits.yaml")["child_zone"]["splits"]["val"] == [KEEP[:16]]
    assert result["summary"]["val"] == {"images": 2, "background_images": 1, "boxes": 1}
    with pytest.raises(FileExistsError):
        filter_dataset(source, tmp_path, policy, command="test")
