"""Join stored fixed-threshold matches to raw predictions and COCO annotations."""

import hashlib
import json
from pathlib import Path


def read_records(run: Path, key: str, checksum: str):
    """Yield JSONL rows, then check the file checksum.

    Rows come before the checksum check, so callers must not write anything
    until the generator is exhausted.
    """
    digest = hashlib.sha256()
    with (run / f"{key}.jsonl").open("rb") as stream:
        for line in stream:
            digest.update(line)
            yield json.loads(line)
    if digest.hexdigest()[:12] != checksum:
        raise ValueError(f"{run}: {key} checksum mismatch")


def _take(items: dict, key, what: str):
    if key not in items:
        raise ValueError(f"Unknown or duplicate {what} {key}")
    return items.pop(key)


def review_boxes(pred, match, image, annotations):
    """Return TP/FP prediction boxes and FN ground truth boxes for one image."""
    for row in (pred, match):
        if (row["image_id"], row["file_name"]) != (image["id"], image["file_name"]):
            raise ValueError("Image mismatch")
    if (pred["width"], pred["height"]) != (image["width"], image["height"]):
        raise ValueError("Image size mismatch")

    boxes = {"tp": [], "fp": [], "fn": []}
    remaining = dict(annotations)
    seen = set()
    for item in match["predictions"]:
        index, result = item["index"], item["result"]
        if index in seen or not 0 <= index < len(pred["detections"]):
            raise ValueError(f"Invalid prediction index {index}")
        seen.add(index)
        det = pred["detections"][index]
        if round(det["score"], 4) != item["score"] or result not in ("tp", "fp"):
            raise ValueError("Prediction mismatch")
        attrs = {"confidence": det["score"], "iou": item["iou"], "prediction_index": index}
        if result == "tp":
            _take(remaining, item["ann_id"], f"annotation in image {image['id']}:")
            attrs["coco_id"] = item["ann_id"]
        boxes[result].append((det["bbox"], attrs))
    for miss in match["missed"]:
        box = _take(remaining, miss["ann_id"], f"annotation in image {image['id']}:")
        boxes["fn"].append((box, {"coco_id": miss["ann_id"], "best_iou": miss["best_iou"]}))
    if remaining:
        raise ValueError("Missing ground truth matches")
    return boxes


def review_rows(run, record, images, annotations):
    matches = {}
    for row in read_records(run, "matches", record["matches_sha256"]):
        if row["image_id"] in matches:
            raise ValueError("Duplicate match row")
        matches[row["image_id"]] = row
    if matches.keys() != images.keys():
        raise ValueError(f"{run}: incomplete split")
    for pred in read_records(run, "predictions", record["predictions_sha256"]):
        idx = pred["image_id"]
        if pred["model_id"] != record["model_id"]:
            raise ValueError(f"{run}: unexpected model")
        match = _take(matches, idx, f"{run}: prediction image")
        yield idx, review_boxes(pred, match, images[idx], annotations.get(idx, {}))
    if matches:
        raise ValueError(f"{run}: incomplete predictions")
