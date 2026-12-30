"""기존 COCO 데이터의 train을 보존하고 val 뒤에 test를 붙인다."""

import csv
import shutil
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from utils.file_io import read_json, read_yaml, sha256_file, write_yaml

from .build_coco import write_config
from .catalog import refresh_for
from .dataset_output import write_annotations


def merge_validation(val, test):
    """val ID는 보존하고 test의 이미지 ID와 라벨 참조를 함께 바꾼다."""
    if val["categories"] != test["categories"]:
        raise ValueError("val과 test의 클래스 정의가 다릅니다.")
    for doc in (val, test):
        ids = {im["id"] for im in doc["images"]}
        if len(ids) != len(doc["images"]):
            raise ValueError("중복 이미지 ID")
        if len({a["id"] for a in doc["annotations"]}) != len(doc["annotations"]):
            raise ValueError("중복 라벨 ID")
        if any(a["image_id"] not in ids for a in doc["annotations"]):
            raise ValueError("이미지 없는 라벨")

    images = list(val["images"])
    labels = list(val["annotations"])
    next_image = max((im["id"] for im in images), default=0) + 1
    next_label = max((a["id"] for a in labels), default=0) + 1
    mapping = {}
    for i, im in enumerate(test["images"], next_image):
        mapping[im["id"]] = i
        images.append(dict(im, id=i))
    for i, ann in enumerate(test["annotations"], next_label):
        labels.append(dict(ann, id=i, image_id=mapping[ann["image_id"]]))
    return dict(val, images=images, annotations=labels)


def _manifest(source, target, expected):
    with source.open(newline="", encoding="utf-8") as src, target.open(
        "w", newline="", encoding="utf-8"
    ) as dst:
        rows = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=rows.fieldnames)
        writer.writeheader()
        for row in rows:
            if expected.pop(row["file_name"], None) != row["split"]:
                raise ValueError(f"manifest와 COCO 불일치: {row['file_name']}")
            if row["split"] == "test":
                row["split"] = "val"
            writer.writerow(row)
    if expected:
        raise ValueError("manifest에 없는 이미지가 있습니다.")


def _merge_counts(counts):
    test = counts.pop("test")
    if isinstance(test, int):
        counts["val"] += test
    else:
        for key, count in test.items():
            counts["val"][key] += count


def convert_dataset(source: Path, config_dir: Path, plan_dir: Path):
    """원본을 유지하고 별도 -2split 데이터셋과 학습 YAML을 만든다."""
    dest = source.with_name(source.name + "-2split")
    config = config_dir / f"{dest.name}.yaml"
    if dest.exists() or config.exists():
        raise FileExistsError(dest)
    meta = read_yaml(source / "metadata.yaml")
    original = meta.get("splits_file") or meta["split_plan"]
    plan = plan_dir / Path(original).name.replace(".splits.yaml", "-2split.splits.yaml")
    meta.update(
        name=dest.name,
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        command=f"python scripts/data/merge_validation.py {source.name}",
        splits_file=str(plan),
        parent_dataset=source.name,
        split_plan_sha256=sha256_file(plan),
    )
    if "split_plan" in meta:
        meta["split_plan"] = str(plan)
    for key in ("summary", "selection_summary", "unique_available"):
        if key in meta:
            _merge_counts(meta[key])
    for counts in meta.get("source_summary", {}).values():
        _merge_counts(counts)

    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        ann = root / "annotations"
        ann.mkdir()
        old = source / "annotations"
        shutil.copyfile(old / "train.json", ann / "train.json")
        expected = {}
        for split in ("train", "val", "test"):
            doc = read_json(old / f"{split}.json")
            for im in doc["images"]:
                if im["file_name"] in expected:
                    raise ValueError(f"중복 파일명: {im['file_name']}")
                expected[im["file_name"]] = split
            if split == "val":
                val = doc
            elif split == "test":
                merged = merge_validation(val, doc)
                write_annotations(ann / "val.json", merged)
        _manifest(source / "manifest.csv", root / "manifest.csv", expected)
        meta["manifest_sha256"] = sha256_file(root / "manifest.csv")
        shutil.copyfile(source / "issues.csv", root / "issues.csv")
        if (source / "images").is_dir():
            (root / "images").symlink_to(Path("..") / source.name / "images")
            meta["image_root"] = str(dest / "images")
        write_yaml(root / "metadata.yaml", meta)
        root.rename(dest)
    write_config(
        config, dest, Path(meta["image_root"]), ["train", "val"], "person",
        generator="scripts/data/merge_validation.py",
    )
    refresh_for(dest)
    return meta["summary"]
