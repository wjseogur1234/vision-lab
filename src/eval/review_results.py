"""Join stored fixed-threshold matches to raw predictions and COCO annotations."""

import csv
import hashlib
import json
from pathlib import Path

from tracking.run_identity import (
    CASE_LABELS,
    REVIEW_ROLES,
    REVIEW_THRESHOLDS,
    mlflow_run_name,
    review_prefix,
    valid_stamp,
)


def result_dir(run: Path) -> Path:
    return run / "evaluation" if (run / "metadata/run.json").is_file() else run


def review_record(path: Path) -> dict:
    raw = path.read_bytes()
    record = json.loads(raw)
    record["_record_sha256"] = hashlib.sha256(raw).hexdigest()
    if isinstance(record.get("dataset"), dict):
        record["dataset"] = record["dataset"]["name"]
    if "run_id" in record:
        record["id"] = record["run_id"]
    return record


def view_identity(run: Path, record: dict) -> dict:
    """Keep the original run identity, independent of the time of import."""
    stamp = record.get("run_name", run.name)
    if not valid_stamp(stamp) or stamp != run.name:
        raise ValueError(f"Inconsistent review timestamp: {stamp} / {run.name}")
    # 이전 시각 단독 표기와 날짜만 붙인 모델명도 읽는다.
    sources = record.get("source_models") or {}
    models = [sources.get(side, {}).get("model_id") for side in ("run_a", "run_b")] if (
        record.get("kind") == "compare"
    ) else [record.get("model_id")]
    titles = {None, stamp}
    if all(models):
        title = mlflow_run_name(stamp, *models)
        titles.update((title, stamp[:10] + title[len(stamp):]))
    if record.get("mlflow_run_name") not in titles:
        raise ValueError(f"Inconsistent review timestamp: {stamp} / {run.name}")
    return {
        "run_id": record.get("run_id") or record["id"],
        "run_name": stamp,
        "split": record.get("split", "val"),
        "experiment_name": record.get("experiment_name"),
        "mlflow_run_id": (record.get("mlflow") or {}).get("run_id") or record.get("mlflow_run_id"),
    }


def case_selections(run: Path, images: dict) -> dict[str, list[int]]:
    """Read the published selection in CSV order, allowing overlap across case types."""
    path = result_dir(run) / "qualitative" / "cases.csv"
    if not path.is_file():
        return {}
    groups = {}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"case_type", "image_id", "file_name"} <= set(rows.fieldnames or []):
            raise ValueError(f"Invalid qualitative columns: {path}")
        for row in rows:
            key, idx = row["case_type"], int(row["image_id"])
            if key not in CASE_LABELS or (key, idx) in seen:
                raise ValueError(f"Invalid or duplicate qualitative case: {key} / {idx}")
            if idx not in images or images[idx]["file_name"] != row["file_name"]:
                raise ValueError(f"Qualitative image mismatch: {idx}")
            seen.add((key, idx))
            groups.setdefault(key, []).append(idx)
    return groups


def _prefix(record, *models):
    prefix = review_prefix(*models)
    return prefix if record.get("split", "val") == "val" else f"{prefix} · {record['split']}"


def evaluation_metadata(run: Path, record: dict, fixed: dict, cases=()) -> dict:
    """Map display names back to the model and the UUID-based sample fields."""
    identity = view_identity(run, record)
    prefix = _prefix(record, record["model_id"])
    short = identity["run_id"][:8]
    return {
        **identity,
        "model": record["model_id"],
        "prediction_field": "pred_" + short,
        "missed_field": "eval_" + short + "_fn",
        "predictions_sha256": record["predictions_sha256"],
        "matches_sha256": record["matches_sha256"],
        "conf": fixed["conf"],
        "iou": fixed["iou"],
        "views": {
            "all": f"{prefix} · all",
            **{key: f"{prefix} · {key.upper()}" for key in ("tp", "fp", "fn")},
            **{key: f"{prefix} · {key}" for key in cases},
        },
    }


def allocate_views(version, previous, existing, slug, *, owned=None):
    """Keep a run's assigned names stable and avoid user-owned names and URLs."""
    names = version["views"]
    before = (previous or {}).get("views", {})
    if previous is not None:
        for key, value in version.items():
            if key == "views" or (key == "split" and previous.get(key, "val") == value):
                continue
            if key in {"experiment_name", "mlflow_run_id"} and previous.get(key) is None:
                continue
            if previous.get(key) != value:
                raise ValueError(f"Conflicting review {key}: {version['run_id']}")

    kind = "eval" if "model" in version else "compare"
    stamp = version["run_name"]
    legacy = {k: stamp + ("" if k == "all" else "-" + k) for k in names}
    prefixed = {k: f"{kind}-{v}" for k, v in legacy.items()}
    identity = version.get("mlflow_run_id") or version["run_id"]
    choices = [names]
    for size in (8, 12, len(identity)):
        choices.append({k: f"{v} · {identity[:size]}" for k, v in names.items()})
        if size >= len(identity):
            break
    # A run may already own its four detection views when case views first arrive.
    # Preserve their exact names (and URLs), even if a new name is already taken.
    if before:
        if not before.keys() <= names.keys():
            raise ValueError(f"Missing saved views for {version['run_id']}")
        old = {k: v for k, v in before.items() if k not in CASE_LABELS}
        if not any(all(c.get(k) == v for k, v in old.items()) for c in (legacy, prefixed, *choices)):
            raise ValueError(f"Unknown saved views for {version['run_id']}")
        if any(not any(c.get(k) == v for c in choices) for k, v in before.items() if k in CASE_LABELS):
            raise ValueError(f"Unknown saved views for {version['run_id']}")
        if all(any(c[k] == v for c in choices) for k, v in before.items()):
            choices = [{**c, **before} for c in choices]
    reserved = {slug(name): name for name in existing if name not in before.values()}
    available = []
    for candidate in choices:
        taken = [reserved[slug(v)] for v in candidate.values() if slug(v) in reserved]
        if not taken:
            available.append(candidate)
        elif owned and all(name in candidate.values() and owned(name) for name in taken):
            # Resume after an interruption between saving the views and dataset.info.
            return candidate
    if available:
        return available[0]
    raise ValueError(f"No free saved view name for {version['run_id']}")


def matches_release(record, dataset, release):
    name = record.get("dataset")
    if not release:
        return name == dataset
    if release["status"] != "verified" or release["profile"] != "full":
        return False
    refs = (*release["aliases"], release["canonical_name"], release["release_key"], release["uid"])
    if dataset not in refs or name not in refs:
        return False
    item = record.get("dataset_inputs", {}).get("evaluation")
    if not item:
        expected = release.get("verified_records", {}).get(record.get("run_id"))
        return bool(
            expected and expected == record.get("_record_sha256")
            and name == dataset and record.get("dataset_hash") == release["dataset_hash"]
        )
    split = record.get("split", "val")
    return (
        split in release["split_digests"] and item.get("split", split) == split
        and item["uid"] == release["uid"]
        and item["release_key"] == release["release_key"]
        and item["dataset_digest"] == release["dataset_digest"]
        and item["split_digest"] == release["split_digests"][split]
    )


def review_release(release, path, split="val"):
    """원본 Run의 전체 해시가 일치해야 과거 평가를 검수본에 연결한다."""
    if not release:
        return release
    verified = {}
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["uid"] != release["uid"] or row["split"] != split or row["status"] != "verified":
                    continue
                if (
                    row["release_key"] != release["release_key"]
                    or row["split_digest"] != release["split_digests"][split]
                    or verified.setdefault(row["run_id"], row["record_sha256"]) != row["record_sha256"]
                ):
                    raise ValueError("검수 입력 색인 충돌")
    return {**release, "verified_records": verified}


def review_metrics(run, record, dataset, val_hash, size, *, release=None, split="val"):
    """Return the verified fixed-threshold metrics for a single projected evaluation."""
    if run.is_symlink() or record.get("kind", record.get("run_kind", "eval")) != "eval":
        return None
    if (
        not matches_release(record, dataset, release)
        or record.get("split") != split
        or record.get("role") not in REVIEW_ROLES
        or record.get("status") != "completed"
        or record.get("experiment_status") == "invalid"
        or record.get("annotation_sha256") != val_hash
    ):
        return None
    raw = (result_dir(run) / "metrics.json").read_bytes()
    if release and hashlib.sha256(raw).hexdigest() != record.get("metrics_sha256"):
        raise ValueError(f"검수용 평가 지표 해시 불일치: {run}")
    metrics = json.loads(raw)
    fixed = metrics["fixed"]
    if (fixed["conf"], fixed["iou"]) != REVIEW_THRESHOLDS:
        return None
    if metrics["counts"]["images"] != size or any(
        metrics["conditions"].get(key) != record.get(key)
        for key in ("dataset", "split", "dataset_hash", "split_hash")
    ):
        raise ValueError(f"Inconsistent validation metrics: {run}")
    return fixed


def find_review_runs(
    root: Path, dataset: str, val_hash: str, size: int, selected=(), *, release=None, split="val",
):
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
        keys = {str(run.relative_to(root)), record.get("id", "")}
        if mid := (record.get("mlflow") or {}).get("run_id"):
            keys.add(mid)
        if path.parent == run:
            keys.add(run.name.split("__", 1)[0])
        if selected and not selected.intersection(keys):
            continue
        if review_metrics(run, record, dataset, val_hash, size, release=release, split=split) is None:
            continue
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


def comparison_selections(
    root: Path, dataset: str, val_hash: str, evaluations: dict, *, release=None, split="val",
):
    """Yield metadata, verified prediction fields and ranked image IDs per comparison."""
    for path in sorted(root.glob("*/run.json")):
        record = review_record(path)
        if (
            record.get("kind") != "compare"
            or record.get("experiment_status") == "invalid"
            or record.get("status") != "completed"
            or not matches_release(record, dataset, release)
            or record.get("split") != split
            or record.get("annotation_sha256") != val_hash
        ):
            continue
        fields = []
        sources = {}
        for name in ("run_a", "run_b"):
            source = record["source_models"][name]
            uid = source["evaluation_run_id"]
            evaluated = evaluations.get("eval_" + uid[:8])
            if not evaluated:
                break
            if evaluated.get("split", "val") != split:
                raise ValueError(f"Different split for {name}: {uid}")
            if evaluated["run_id"] != uid or any(
                evaluated[key] != source[key] for key in ("predictions_sha256", "matches_sha256")
            ):
                raise ValueError(f"Different evaluation for {name}: {uid}")
            if "model_id" in source and source["model_id"] != evaluated["model"]:
                raise ValueError(f"Different model for {name}: {uid}")
            if source.get("evaluation_run_name", evaluated.get("run_name")) != evaluated.get("run_name"):
                raise ValueError(f"Different timestamp for {name}: {uid}")
            mlflow_id = evaluated.get("mlflow_run_id")
            linked_id = source.get("evaluation_mlflow_run_id")
            if mlflow_id and linked_id and linked_id != mlflow_id:
                raise ValueError(f"Different MLflow run for {name}: {uid}")
            sources[name] = {
                "evaluation_run_id": uid,
                "model_id": evaluated["model"],
                "mlflow_run_id": mlflow_id or linked_id,
            }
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
            ranked = {
                key: [image_id for _, image_id in sorted(rows)]
                for key, rows in groups.items() if rows
            }
            if not ranked:
                continue
            identity = view_identity(path.parent, record)
            prefix = _prefix(record, sources["run_a"]["model_id"], sources["run_b"]["model_id"])
            metadata = {
                **identity,
                "comparison_sha256": record["comparison_sha256"],
                "sources": sources,
                "views": {key: f"{prefix} · {key}" for key in ranked},
            }
            yield metadata, fields, ranked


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
