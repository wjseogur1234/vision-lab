"""Join verified evaluation counts and metadata by split, image, file and annotation."""

import csv
import hashlib
import json
from collections import Counter

COUNTS = ("tp", "fp", "fn")
ENVIRONMENT = (
    "location", "camera", "camera_kind", "weather", "time_of_day",
    "crosswalk", "road_type", "light", "blocked",
)
IMAGE_FIELDS = (
    "source", "source_media_type", "capture_group", "video_id", "presence", "density",
    "resolution", *ENVIRONMENT,
)


def _check(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()[:12]
    if actual != expected:
        raise ValueError(f"Filter input hash mismatch: {path}")


def _rows(path, target, split=None):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if split and row["split"] != split:
                continue
            idx = int(row["image_id"])
            if idx not in target.images or row["file_name"] != target.images[idx]["file_name"]:
                raise ValueError(f"Wrong image in {path}: {idx}")
            yield idx, row


def read_counts(run, target, record, fixed):
    """Do not publish even a partial count table until all image and run totals agree."""
    path = run / "per_image.csv"
    _check(path, record["per_image_sha256"])
    counts = {}
    for idx, row in _rows(path, target):
        tp, fp, fn = values = tuple(int(row[key]) for key in COUNTS)
        if (idx in counts or min(values) < 0 or int(row["pred"]) != tp + fp
                or int(row["gt"]) != tp + fn or tp + fn != len(target.annotations.get(idx, {}))):
            raise ValueError(f"Inconsistent image counts: {idx}")
        counts[idx] = values
    if (counts.keys() != target.images.keys()
            or tuple(map(sum, zip(*counts.values()))) != tuple(fixed[k] for k in COUNTS)):
        raise ValueError(f"Incorrect split or counts: {path}")
    return counts


def read_metadata(target, build_hash):
    folder = target.folder
    meta = folder.parent / "metadata" / folder.name
    build_path = meta / "build.json"
    _check(build_path, build_hash)
    build = json.loads(build_path.read_bytes())
    if build["schema_version"] != 1:
        raise ValueError(f"Unknown metadata schema: {meta}")
    for name in ("manifest.csv", f"annotations/{target.split}.json"):
        _check(folder / name, build["inputs"][name])
    images, objects = {}, {}
    for idx, row in _rows(meta / "images.csv", target, target.split):
        image = target.images[idx]
        if (idx in images or int(row["person_count"]) != len(target.annotations.get(idx, {}))
                or any(int(row[k]) != image[k] for k in ("width", "height"))):
            raise ValueError(f"Invalid image metadata: {idx}")
        row["source_media_type"] = row["media_type"]
        images[idx] = {k: row[k] for k in IMAGE_FIELDS}
    if images.keys() != target.images.keys():
        raise ValueError(f"Incomplete image metadata: {meta}")
    for idx, row in _rows(meta / "objects.csv", target, target.split):
        ann = int(row["ann_id"])
        box = target.annotations.get(idx, {}).get(ann)
        if (box is None or (idx, ann) in objects
                or any(round(x, 2) != float(row[k]) for k, x in zip("xywh", box))
                or row["size_bucket"] not in ("small", "medium", "large")
                or row["touches_border"] not in ("true", "false")):
            raise ValueError(f"Invalid object metadata: {idx}/{ann}")
        objects[idx, ann] = {
            "size_bucket": row["size_bucket"], "touches_border": row["touches_border"] == "true",
            "area_px": float(row["area"]),
        }
    if len(objects) != sum(map(len, target.annotations.values())):
        raise ValueError(f"Incomplete object metadata: {meta}")
    return images, objects


def box_features(box, width, height):
    """COCO box in pixels. Use the prediction geometry for an unmatched FP."""
    x, y, w, h = box
    area = w * h
    return {
        "size_bucket": "small" if area < 1024 else "medium" if area < 9216 else "large",
        "touches_border": x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1,
        "area_px": round(area, 2),
    }


def image_features(count):
    return {
        "presence": "positive" if count else "negative",
        "density": "none" if count == 0 else "single" if count == 1 else (
            "multiple" if count < 10 else "crowd"
        ),
    }


def count_fields(version):
    short = version["run_id"][:8]
    return [f"{key}_{short}" for key in COUNTS]


def patch_sample(sample, target, idx, tables, metadata, include_gt):
    """Only add derived properties. Never replace a Detection, its ID, geometry, or tags."""
    by_image, by_object = metadata
    image = target.images[idx]
    width, height = image["width"], image["height"]
    annotations = target.annotations.get(idx, {})
    updates = {}

    def apply(field, position, detection, ann):
        pixels = [v * scale for v, scale in zip(detection["bounding_box"], (width, height) * 2)]
        prefix = f"{field}.detections.{position}."
        if ann is None:
            attrs = box_features(pixels, width, height)
        else:
            if ann not in annotations:
                raise ValueError(f"Unknown annotation {idx}/{ann}")
            if (field == "ground_truth" or field.startswith("eval_")) and any(
                abs(a - b) > 0.001 for a, b in zip(pixels, annotations[ann])
            ):
                raise ValueError(f"Edited ground truth at {idx}/{ann}")
            attrs = by_object[idx, ann] if by_object else box_features(annotations[ann], width, height)
        for k, value in attrs.items():
            if detection.get(k) != value:
                updates[prefix + k] = value

    if include_gt:
        truth = sample["ground_truth"]["detections"]
        if len(truth) != len(annotations):
            raise ValueError(f"Different label count at {idx}")
        attrs = by_image[idx] if by_image else image_features(len(truth))
        for k, value in attrs.items():
            if sample.get(k) != value:
                updates[k] = value
        # Catalog imports preserve COCO order; older curated imports also carry the ID.
        seen_gt = set()
        for pos, (fallback, det) in enumerate(zip(annotations, truth)):
            ann = det.get("ann_id", det.get("coco_id", fallback))
            if det.get("coco_id", ann) != ann or ann in seen_gt:
                raise ValueError(f"Different annotation at {idx}/{ann}")
            seen_gt.add(ann)
            apply("ground_truth", pos, det, ann)
            if "coco_id" not in det:
                updates[f"ground_truth.detections.{pos}.coco_id"] = ann

    for version, counts in tables:
        counts_here = counts[idx]
        observed = Counter()
        seen = set()
        for field in (version["prediction_field"], version["missed_field"]):
            for pos, det in enumerate((sample.get(field) or {}).get("detections", [])):
                result = det["result"]
                if result not in COUNTS or (result == "fn") != (field == version["missed_field"]):
                    raise ValueError(f"Invalid {field} result: {result}")
                observed[result] += 1
                ann = None if result == "fp" else det["coco_id"]
                if ann is not None:
                    if ann in seen:
                        raise ValueError(f"Duplicate annotation at {idx}/{ann}")
                    seen.add(ann)
                apply(field, pos, det, ann)
        if tuple(observed[k] for k in COUNTS) != counts_here or seen != annotations.keys():
            raise ValueError(f"Stored label mismatch: {version['run_id']} / {idx}")
        updates.update(zip(count_fields(version), counts_here))
    return updates
