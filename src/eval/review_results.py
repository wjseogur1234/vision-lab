"""Join stored fixed-threshold matches to raw predictions and COCO annotations."""

import hashlib
import json
from pathlib import Path


def find_review_runs(root: Path, dataset: str, val_hash: str, size: int, selected=()):
    """Find complete fixed-threshold validation results for the mounted labels."""
    runs = {}
    selected = set(selected)
    for path in sorted(root.glob("*/run.json")):
        if path.parent.is_symlink():
            continue
        number = path.parent.name.split("__", 1)[0]
        if selected and number not in selected:
            continue
        record = json.loads(path.read_bytes())
        if (
            record.get("dataset") != dataset
            or record.get("split") != "val"
            or record.get("role") != "finetuned"
            or record.get("status") != "completed"
            or record.get("experiment_status") == "invalid"
            or record.get("annotation_sha256") != val_hash
        ):
            continue
        metrics = json.loads((path.parent / "metrics.json").read_bytes())
        fixed = metrics["fixed"]
        if (fixed["conf"], fixed["iou"]) != (0.25, 0.5):
            continue
        if metrics["counts"]["images"] != size or any(
            metrics["conditions"].get(key) != record.get(key)
            for key in ("dataset", "split", "dataset_hash", "split_hash")
        ):
            raise ValueError(f"Inconsistent validation metrics: {path.parent}")
        model = record["model"]
        if model in runs:
            raise ValueError(
                f"Multiple validations for {model}: {runs[model]}, {path.parent}. "
                "Select one per model with REVIEW_RUNS=run-027,run-028"
            )
        runs[model] = path.parent

    missing = selected - {p.name.split("__", 1)[0] for p in runs.values()}
    if missing:
        raise ValueError(f"No matching validation results for {sorted(missing)}")
    return runs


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
