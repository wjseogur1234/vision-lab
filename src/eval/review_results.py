"""Join stored fixed-threshold matches to raw predictions and COCO annotations."""

import csv
import hashlib
import json
from pathlib import Path


def result_dir(run: Path) -> Path:
    return run / "evaluation" if (run / "metadata/run.json").is_file() else run


def review_record(path: Path) -> dict:
    record = json.loads(path.read_bytes())
    if isinstance(record.get("dataset"), dict):
        record["dataset"] = record["dataset"]["name"]
    if "run_id" in record:
        record["id"] = record["run_id"]
    return record


def find_review_runs(root: Path, dataset: str, val_hash: str, size: int, selected=()):
    """Find complete fixed-threshold validation results for the mounted labels."""
    runs = {}
    selected = set(selected)
    matched = set()
    paths = [*root.glob("*/run.json"), *root.glob("eval/*/run.json"),
             *root.glob("*/*/metadata/run.json")]
    for path in sorted(paths):
        run = path.parents[1] if path.parent.name == "metadata" else path.parent
        if run.is_symlink():
            continue
        record = review_record(path)
        if record.get("kind", record.get("run_kind", "eval")) != "eval":
            continue
        keys = {str(run.relative_to(root)), record.get("id", "")}
        if path.parent == run:
            keys.add(run.name.split("__", 1)[0])
        if selected and not selected.intersection(keys):
            continue
        if (
            record.get("dataset") != dataset
            or record.get("split") != "val"
            or record.get("role") not in ("finetuned", "initial_baseline", "candidate", "current_best")
            or record.get("status") != "completed"
            or record.get("experiment_status") == "invalid"
            or record.get("annotation_sha256") != val_hash
        ):
            continue
        metrics = json.loads((result_dir(run) / "metrics.json").read_bytes())
        fixed = metrics["fixed"]
        if (fixed["conf"], fixed["iou"]) != (0.25, 0.5):
            continue
        if metrics["counts"]["images"] != size or any(
            metrics["conditions"].get(key) != record.get(key)
            for key in ("dataset", "split", "dataset_hash", "split_hash")
        ):
            raise ValueError(f"Inconsistent validation metrics: {run}")
        model = record["model"]
        if record.get("schema_version") == 2:
            model = record["run_id"]
        if model in runs:
            raise ValueError(
                f"Multiple validations for {model}: {runs[model]}, {run}. "
                "Set REVIEW_RUNS to timestamps or full run IDs"
            )
        runs[model] = run
        matched.update(keys)

    missing = selected - matched
    if missing:
        raise ValueError(f"No matching validation results for {sorted(missing)}")
    return runs


def comparison_selections(root: Path, dataset: str, val_hash: str, evaluations: dict):
    """Yield only matching, ranked cases for already imported prediction fields."""
    for path in sorted(root.glob("*/run.json")):
        record = review_record(path)
        if (
            record.get("kind") != "compare"
            or record.get("status") != "completed"
            or record.get("dataset") != dataset
            or record.get("split") != "val"
            or record.get("annotation_sha256") != val_hash
        ):
            continue
        fields = []
        for name in ("run_a", "run_b"):
            source = record["source_models"][name]
            uid = source["evaluation_run_id"]
            evaluated = evaluations.get("eval_" + uid[:8])
            if not evaluated:
                break
            if evaluated["run_id"] != uid or any(
                evaluated[key] != source[key] for key in ("predictions_sha256", "matches_sha256")
            ):
                raise ValueError(f"Different evaluation for {name}: {uid}")
            fields.extend([evaluated["prediction_field"], evaluated["missed_field"]])
        else:
            table = path.with_name("comparison.csv")
            if hashlib.sha256(table.read_bytes()).hexdigest() != record["comparison_sha256"]:
                raise ValueError(f"Comparison checksum mismatch: {table}")
            groups = {"improved": [], "degraded": []}
            with table.open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    if row["rank"]:
                        groups[row["category"]].append((int(row["rank"]), int(row["image_id"])))
            for name, rows in groups.items():
                if rows:
                    yield record["run_name"], name, fields, [i for _, i in sorted(rows)]


def read_records(run: Path, key: str, checksum: str):
    """Yield JSONL rows, then check the file checksum.

    Rows come before the checksum check, so callers must not write anything
    until the generator is exhausted.
    """
    digest = hashlib.sha256()
    folder = result_dir(run)
    path = folder / f"{key}.jsonl"
    if key == "predictions" and (folder / "predictions.json").is_file():
        path = folder / "predictions.json"
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if path.suffix == ".json":
                # The writer emits one array element per line.
                line = line.strip().removesuffix(b",")
                if line in (b"[", b"]", b""):
                    continue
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
