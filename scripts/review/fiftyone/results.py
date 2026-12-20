"""
Attaches per-model TP/FP/FN validation results to the review dataset.
"""
import os
from collections import defaultdict
from pathlib import Path

import fiftyone.core.fields as fof
import fiftyone.core.labels as fol
from common import (
    DATASET_DIR,
    EVAL_DATASET,
    EVAL_DIR,
    RESULT_COLORS,
    SPLIT_SIZES,
    VAL_HASH,
    logger,
    make_detection,
    read_json,
)
from fiftyone import ViewField as F
from review_results import (
    comparison_selections,
    find_review_runs,
    result_dir,
    review_record,
    review_rows,
)


def import_results(dataset):
    """Attach only matching results, keeping saved fields when local runs are removed."""
    if not EVAL_DIR.is_dir():
        raise FileNotFoundError(f"Missing evaluation mount: {EVAL_DIR}")
    selected = [s.strip() for s in os.getenv("REVIEW_RUNS", "").split(",") if s.strip()]
    runs = find_review_runs(
        EVAL_DIR, EVAL_DATASET, VAL_HASH, SPLIT_SIZES["val"], selected
    )
    tracking = {
        "version": 2, "task": "detect", "dataset_name": EVAL_DATASET,
        "annotation_sha256": VAL_HASH, "split": "val", "ground_truth": "ground_truth",
        "run_id": "local UUID", "source": "matches.jsonl",
    }
    if dataset.info.get("run_tracking") != tracking:
        dataset.info["run_tracking"] = tracking
        dataset.save()
    if not runs:
        logger.info("No matching local validation results for %s", EVAL_DATASET)
        return

    images, annotations = _load_val_annotations()
    val_view = dataset.match(F("split") == "val")
    sample_ids = _get_val_sample_ids(val_view, images)
    for run_dir in runs.values():
        record, expected = _load_eval_run(run_dir)
        uid = record["id"]
        short = uid[:8]
        key = "eval_" + short
        pred = "pred_" + short
        missed = key + "_fn"
        versions = dataset.info.get("evaluations", {})
        version = {
            "run_id": uid, "run_name": run_dir.name, "model": record["model_id"],
            "prediction_field": pred, "missed_field": missed,
            "predictions_sha256": record["predictions_sha256"],
            "matches_sha256": record["matches_sha256"],
            "conf": expected["conf"], "iou": expected["iou"],
        }
        if key in versions and versions[key] != version:
            raise ValueError(f"Conflicting evaluation or run prefix: {key}")
        if key not in versions and any(dataset.has_sample_field(f) for f in (pred, missed)):
            raise ValueError(f"Untracked fields for {key}")
        if key in versions and all(dataset.has_sample_field(f) for f in (pred, missed)):
            logger.info("Reusing %s", uid)
            continue

        labels = _load_result_labels(run_dir, record, images, annotations, sample_ids)
        for name in RESULT_COLORS:
            count = sum(len(boxes.detections) for boxes in labels[name].values())
            if count != expected[name]:
                raise ValueError(f"{uid}: expected {expected[name]} {name} boxes, found {count}")

        combined = {}
        for name in ("tp", "fp"):
            for sample_id, boxes in labels[name].items():
                combined.setdefault(sample_id, []).extend(boxes.detections)
        predictions = {k: fol.Detections(detections=v) for k, v in combined.items()}
        for field, data, count in (
            (pred, predictions, expected["tp"] + expected["fp"]),
            (missed, labels["fn"], expected["fn"]),
        ):
            if not dataset.has_sample_field(field):
                dataset.add_sample_field(
                    field, fof.EmbeddedDocumentField, embedded_doc_type=fol.Detections,
                )
            dataset.set_values(
                field, {sid: data.get(sid) for sid in sample_ids.values()},
                key_field="id", expand_schema=False, progress=False,
            )
            if val_view.count(field + ".detections") != count:
                raise ValueError(f"Unexpected count for {field}")

        visible = ["split", "image_id", "video", "ground_truth"]
        name = record["model"].replace("_", "-") + "-" + short
        view = val_view.select_fields(visible + [pred, missed])
        dataset.save_view(name, view, overwrite=True)
        for result, color in RESULT_COLORS.items():
            if result == "fn":
                subset = val_view.exists(missed).select_fields(visible + [missed])
            else:
                subset = val_view.filter_labels(pred, F("result") == result).select_fields(visible + [pred])
            dataset.save_view(name + "-" + result, subset, color=color, overwrite=True)
        dataset.info["evaluations"] = {**versions, key: version}
        dataset.save()

    for stamp, category, fields, ids in comparison_selections(
        EVAL_DIR, EVAL_DATASET, VAL_HASH, dataset.info.get("evaluations", {})
    ):
        view = val_view.select([sample_ids[i] for i in ids], ordered=True)
        name = f"compare-{stamp}-{category}"
        dataset.save_view(
            name, view.select_fields(["split", "image_id", "video", "ground_truth", *fields]),
            overwrite=True,
        )


def _load_val_annotations():
    """Loads the validation COCO images and boxes.

    Returns:
        a tuple of

        -   a dict mapping image IDs to COCO image dicts
        -   a dict mapping image IDs to dicts of annotation ID to bbox
    """
    coco = read_json(DATASET_DIR / "annotations" / "val.json")
    images = {image["id"]: image for image in coco["images"]}
    annotations = defaultdict(dict)
    for ann in coco["annotations"]:
        annotations[ann["image_id"]][ann["id"]] = ann["bbox"]

    return images, annotations


def _get_val_sample_ids(val_view, images):
    """Maps validation image IDs to sample IDs after checking the split.

    Args:
        val_view: a :class:`fiftyone.core.view.DatasetView` of the
            validation samples
        images: a dict mapping image IDs to COCO image dicts

    Returns:
        a dict mapping image IDs to sample IDs

    Raises:
        ValueError: if the samples do not match the COCO validation split
    """
    ids, image_ids, filepaths = val_view.values(
        ["id", "image_id", "filepath"]
    )
    sample_ids = dict(zip(image_ids, ids))
    if len(ids) != SPLIT_SIZES["val"] or sample_ids.keys() != images.keys():
        raise ValueError("Unexpected validation split")

    for image_id, filepath in zip(image_ids, filepaths):
        expected = DATASET_DIR / "images" / images[image_id]["file_name"]
        if Path(filepath) != expected:
            raise ValueError(
                f"Unexpected filepath '{filepath}'; expected '{expected}'"
            )

    return sample_ids


def _load_eval_run(run_dir):
    """Loads and validates an evaluation run record.

    Args:
        run_dir: the run directory

    Returns:
        a tuple of ``(record, fixed)``, where ``fixed`` holds the expected
        TP/FP/FN counts at the fixed thresholds

    Raises:
        ValueError: if the run does not match the expected evaluation
    """
    path = run_dir / "metadata/run.json"
    record = review_record(path if path.is_file() else run_dir / "run.json")
    fixed = read_json(result_dir(run_dir) / "metrics.json")["fixed"]
    actual = (
        record["status"],
        record["dataset"],
        record["split"],
        fixed["conf"],
        fixed["iou"],
    )
    expected = ("completed", EVAL_DATASET, "val", 0.25, 0.5)
    if actual != expected:
        raise ValueError(
            f"Unexpected evaluation run '{run_dir}': {actual} != {expected}"
        )

    return record, fixed


def _load_result_labels(run_dir, record, images, annotations, sample_ids):
    """Builds TP/FP/FN detections for each validation sample.

    Args:
        run_dir: the run directory
        record: the run record
        images: a dict mapping image IDs to COCO image dicts
        annotations: a dict mapping image IDs to dicts of annotation ID to
            bbox
        sample_ids: a dict mapping image IDs to sample IDs

    Returns:
        a dict mapping result types to dicts of sample ID to
        :class:`fiftyone.core.labels.Detections`
    """
    labels = {key: {} for key in RESULT_COLORS}
    for image_id, boxes in review_rows(run_dir, record, images, annotations):
        image = images[image_id]
        for key, items in boxes.items():
            if not items:
                continue

            labels[key][sample_ids[image_id]] = fol.Detections(
                detections=[
                    make_detection(
                        box,
                        image["width"],
                        image["height"],
                        result=key,
                        **attributes,
                    )
                    for box, attributes in items
                ]
            )

    return labels
