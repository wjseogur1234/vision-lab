"""110 v2의 학습 라벨에 승인된 검수표를 한 번 적용한다."""

import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from utils.file_io import read_csv, read_yaml, sha256_file, write_csv, write_yaml

from .build_coco import write_config
from .catalog import refresh_for
from .dataset_input import read_dataset_inputs
from .dataset_output import write_annotations
from .filter_validation import _check_inputs

# v3에 승인한 두 검수표를 고정한다. 이후 검수 결과는 새 버전으로 분리한다.
TABLES = {
    "delta.csv": "6f46db7e4bf8e0296d4b9677fc02fa1767057b7a1299472d711586ed6850e19f",
    "removed.csv": "aa3d472703cca1703e4cdce6b279f53b09855ce2f13592aaa6e086eb41b74c85",
}


def reviewed_annotations(train, additions, removals):
    images = {im["id"]: im for im in train["images"]}
    original = train["annotations"]
    ids = {a["id"] for a in original}
    remove = {(int(r["image_id"]), int(r["annotation_id"])) for r in removals}
    kept = [a for a in original if (a["image_id"], a["id"]) not in remove]
    if len(original) - len(kept) != len(removals) or len(ids) != len(original):
        raise ValueError("삭제 대상 또는 기존 라벨 ID 확인 필요")
    for row in additions:
        image_id, uid = int(row["image_id"]), int(row["annotation_id"])
        im = images.get(image_id)
        if not im or im["file_name"] != row["file_name"] or uid in ids:
            raise ValueError(f"추가 라벨 ID 또는 이미지 불일치: {uid}")
        box = json.loads(row["bbox"])
        x, y, w, h = box
        if not (0 <= x < x + w <= im["width"] and 0 <= y < y + h <= im["height"]):
            raise ValueError(f"박스 범위 오류: {uid}")
        ids.add(uid)
        kept.append({
            "id": uid,
            "image_id": image_id,
            "category_id": 1,
            "bbox": box,
            "area": round(w * h, 2),
            "iscrowd": 0,
        })
    return kept


def build_reviewed(source: Path, audit: Path, config_dir: Path, *, command: str):
    if source.name != "detect-person-110-100k-640-2split-v2" or not (source / "images").is_dir():
        raise ValueError("이미지가 있는 110 2split-v2가 필요합니다.")
    dest = source.with_name(source.name.removesuffix("v2") + "v3")
    config = config_dir / f"{dest.name}.yaml"
    for path in (dest, config):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    for name, digest in TABLES.items():
        if sha256_file(audit / name) != digest:
            raise ValueError(f"검수표 변경: {name}")
    docs, rows, hashes = read_dataset_inputs(source, ("train", "val"))
    if (hashes["annotations/train.json"], hashes["annotations/val.json"]) != (
        "59ebc8dcd7ca", "748a563912a4"
    ):
        raise ValueError("110 v2 라벨 해시 불일치")
    meta = read_yaml(source / "metadata.yaml")
    plan = read_yaml(source / "splits.yaml")
    _check_inputs(docs, rows, plan)
    train = docs["train"]
    train["annotations"] = reviewed_annotations(
        train, read_csv(audit / "delta.csv"), read_csv(audit / "removed.csv")
    )
    counts = Counter(a["image_id"] for a in train["annotations"])
    by_file = {im["file_name"]: counts[im["id"]] for im in train["images"]}
    for row in rows:
        if row["split"] == "train":
            row["num_persons"] = by_file[row["file_name"]]
    _check_inputs(docs, rows, plan)
    for summary in (meta["summary"], meta["selection_summary"], plan["child_zone"]["summary"]):
        summary["train"]["boxes"] = len(train["annotations"])
    meta.update(
        name=dest.name, parent_dataset=source.name, parent_hashes=hashes,
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"), command=command,
        image_root=str(dest / "images"), splits_file=str(dest / "splits.yaml"),
        split_plan=str(dest / "splits.yaml"), parent_splits_file=str(source / "splits.yaml"),
        parent_split_sha256=sha256_file(source / "splits.yaml"), review_sha256=TABLES,
    )
    plan["parent_split_sha256"] = meta["parent_split_sha256"]
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        (root / "annotations").mkdir()
        for name in ("annotations/val.json", "issues.csv", "exclusions.csv"):
            shutil.copyfile(source / name, root / name)
        for name in TABLES:
            shutil.copyfile(audit / name, root / name)
        write_annotations(root / "annotations/train.json", train)
        write_csv(root / "manifest.csv", list(rows[0]), rows)
        write_yaml(root / "splits.yaml", plan)
        meta["split_plan_sha256"] = sha256_file(root / "splits.yaml")
        meta["manifest_sha256"] = sha256_file(root / "manifest.csv")
        write_yaml(root / "metadata.yaml", meta)
        (root / "images").symlink_to(Path("..") / source.name / "images")
        root.rename(dest)
    write_config(
        config, dest, dest / "images", ["train", "val"], "person",
        generator="scripts/data/review_train.py",
    )
    refresh_for(dest)
    return meta
