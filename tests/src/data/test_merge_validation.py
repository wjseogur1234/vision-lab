import json

import pytest
import yaml

from data.merge_validation import convert_dataset, merge_validation


def document(name):
    return {
        "images": [{"id": 4, "file_name": name}],
        "annotations": [{"id": 9, "image_id": 4, "category_id": 1, "bbox": [1, 2, 3, 4]}],
        "categories": [{"id": 1, "name": "person"}],
    }


def test_convert_preserves_train_and_remaps_validation(tmp_path):
    source = tmp_path / "person"
    ann = source / "annotations"
    ann.mkdir(parents=True)
    (source / "issues.csv").write_text("issue\n")
    (tmp_path / "plan-2split.splits.yaml").write_text("ratios: {train: 0.7, val: 0.3}")
    rows = ["file_name,split,source_split"]
    summary = {}
    for split in ("train", "val", "test"):
        rows.append(f"{split}.jpg,{split},{split}")
        (ann / f"{split}.json").write_text(json.dumps(document(split + ".jpg")))
        summary[split] = {"images": 1, "boxes": 1}
    (source / "manifest.csv").write_text("\n".join(rows))
    meta = {"splits_file": "plan.splits.yaml", "image_root": "data/raw", "summary": summary}
    (source / "metadata.yaml").write_text(yaml.safe_dump(meta))

    counts = convert_dataset(source, tmp_path, tmp_path)
    dest = tmp_path / "person-2split"
    assert counts == {"train": {"images": 1, "boxes": 1}, "val": {"images": 2, "boxes": 2}}
    assert (dest / "annotations/train.json").read_bytes() == (ann / "train.json").read_bytes()
    assert (ann / "test.json").exists() and not (dest / "annotations/test.json").exists()
    val = json.loads((dest / "annotations/val.json").read_text())
    assert [im["id"] for im in val["images"]] == [4, 5]
    assert [(a["id"], a["image_id"]) for a in val["annotations"]] == [(9, 4), (10, 5)]
    assert "test.jpg,val,test" in (dest / "manifest.csv").read_text()
    config = yaml.safe_load((tmp_path / "person-2split.yaml").read_text())
    assert set(config["annotations"]) == {"train", "val"}
    with pytest.raises(FileExistsError):
        convert_dataset(source, tmp_path, tmp_path)


def test_merge_rejects_orphan_label():
    test = document("test.jpg")
    test["annotations"][0]["image_id"] = 77
    with pytest.raises(ValueError, match="이미지 없는 라벨"):
        merge_validation(document("val.jpg"), test)
