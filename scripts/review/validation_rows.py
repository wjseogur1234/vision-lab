"""Read registered validation splits and stream their COCO labels and metadata."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from data.metadata import (
    IMAGE_FIELDS,
    OBJECT_FIELDS,
    build_metadata,
    density_bucket,
    size_bucket,
    touches_border,
    validate_metadata_tables,
)
from tracking.layout import DATASET_ALIASES, experiment_name
from utils.file_io import read_json, read_yaml, sha256_file

RAW = Path("data/processed/raw")
ALIASES = ("mix-f1", "110-f1")


def _val_rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError(f"Unexpected metadata columns: {path}")
        return [row for row in reader if row["split"] == "val"]


def _join(coco, images, objects):
    if {c["id"]: c["name"] for c in coco["categories"]} != {1: "person"}:
        raise ValueError("Expected person detection labels")
    ids = {img["id"]: img for img in coco["images"]}
    names = {("val", img["file_name"]) for img in ids.values()}
    anns = {ann["id"]: ann for ann in coco["annotations"]}
    if len(names) != len(coco["images"]) or len(anns) != len(coco["annotations"]):
        raise ValueError("Duplicate COCO image or annotation")
    validate_metadata_tables(images, objects, names, {("val", key) for key in anns})
    sources = {int(row["image_id"]): row["source"] for row in images}
    boxes = defaultdict(list)
    for row in objects:
        idx, aid = int(row["image_id"]), int(row["ann_id"])
        img, ann = ids[idx], anns[aid]
        xywh = ann["bbox"]
        if (ann["image_id"] != idx or ann["category_id"] != 1
                or row["source"] != sources[idx]
                or row["file_name"] != img["file_name"]
                or any(float(row[k]) != round(x, 2) for k, x in zip("xywh", xywh))
                or float(row["area"]) != round(ann["area"], 2)
                or row["size_bucket"] != size_bucket(ann["area"])
                or (row["touches_border"] == "true") != touches_border(
                    xywh, img["width"], img["height"]
                )):
            raise ValueError(f"Invalid object metadata for image {idx}, annotation {aid}")
        boxes[idx].append({
            "ann_id": aid, "bbox": xywh, "area": ann["area"],
            "size_bucket": row["size_bucket"], "touches_border": row["touches_border"] == "true",
        })

    for row in images:
        for key in ("image_id", "width", "height", "person_count"):
            row[key] = int(row[key])
        idx = row["image_id"]
        img = ids.pop(idx)
        rel = Path(row["file_name"])
        detections = boxes.pop(idx, [])
        if (rel.is_absolute() or ".." in rel.parts
                or any(row[k] != img[k] for k in ("file_name", "width", "height"))
                or len(detections) != row["person_count"]
                or row["density"] != density_bucket(len(detections))
                or row["presence"] != ("positive" if detections else "negative")):
            raise ValueError(f"Invalid image metadata for {idx}")
        # FiftyOne reserves media_type for the displayed JPEG, including extracted frames.
        row["source_media_type"] = row.pop("media_type")
        yield row, detections
    if ids or boxes:
        raise ValueError("Incomplete validation metadata")


def validation_images(release, raw, source):
    """Use the verified raw-image reference, otherwise follow the processed images link."""
    name = release["canonical_name"]
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError(f"Invalid validation release: {name}")
    folder = raw / name
    path = folder / "metadata.yaml"
    if sha256_file(path) != release["metadata_sha256"]:
        raise ValueError(f"Different dataset metadata for {name}")
    if read_yaml(path).get("image_root") == "data/raw":
        return source
    return folder / "images"


def validation_data(release, *, raw=RAW, allow_derived=False):
    name = release["canonical_name"]
    if (Path(name).name != name or name in ("", ".", "..")
            or release["profile"] != "full" or release["status"] != "verified"
            or Path(release["path"]) != RAW / name):
        raise ValueError(f"Unexpected validation release: {name}")
    folder = raw / name
    meta = raw / "metadata" / name
    if not meta.exists() and allow_derived:
        # An evaluation without enrichment still has COCO and a verified manifest.
        # Derive the basic val attributes without writing to the processed dataset.
        with TemporaryDirectory() as temp:
            meta = Path(temp) / "metadata"
            build_metadata(folder, meta, splits=("val",), enrich_raw_meta=False)
            header, rows = _validated_rows(release, folder, meta)
            header["info"]["metadata_sha256"] = {}
            return header, rows
    return _validated_rows(release, folder, meta)


def _validated_rows(release, folder, meta):
    name = release["canonical_name"]
    build = read_json(meta / "build.json")
    val = folder / "annotations/val.json"
    annotation = sha256_file(val)
    manifest = sha256_file(folder / "manifest.csv")
    if (build["schema_version"] != 1 or manifest != release["manifest_sha256"]
            or manifest[:12] != build["inputs"]["manifest.csv"]
            or annotation[:12] != build["inputs"]["annotations/val.json"]):
        raise ValueError(f"Metadata inputs changed for {name}")

    coco = read_json(val)
    counts = build["counts"]["by_split"]["val"]
    if (len(coco["images"]) != release["counts"]["val"]
            or len(coco["images"]) != counts["images"]
            or len(coco["annotations"]) != counts["objects"]):
        raise ValueError(f"Unexpected validation counts for {name}")
    info = {
        "canonical_name": name, "uid": release["uid"], "release_key": release["release_key"],
        "split": "val", "split_digest": release["split_digests"]["val"],
        "annotation_sha256": annotation, "manifest_sha256": manifest,
        "metadata_sha256": {f: sha256_file(meta / f)
                            for f in ("build.json", "images.csv", "objects.csv")},
    }
    images = _val_rows(meta / "images.csv", IMAGE_FIELDS)
    objects = _val_rows(meta / "objects.csv", OBJECT_FIELDS)
    rows = list(_join(coco, images, objects))
    # Use the same name as MLflow without loading a model or any evaluation outputs.
    evaluation = experiment_name({}, "eval", dataset=name)
    return {"name": evaluation, "info": info, "counts": counts}, rows


def main():
    releases = read_yaml(Path("data/registry/datasets.yaml"))["releases"]
    for alias in ALIASES:
        release, = [r for r in releases if r["profile"] == "full"
                    and DATASET_ALIASES.get(r["canonical_name"]) == alias]
        header, rows = validation_data(release)
        print(json.dumps(header))
        for fields, boxes in rows:
            print(json.dumps([fields, boxes], ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
