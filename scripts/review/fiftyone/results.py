"""
Attaches per-model TP/FP/FN validation results to the review dataset.
"""
from collections import defaultdict
from pathlib import Path

import fiftyone.core.fields as fof
import fiftyone.core.labels as fol
from common import (
    DATASET_DIR,
    EVAL_DATASET,
    EVAL_DIR,
    EVAL_RUNS,
    RESULT_COLORS,
    SPLIT_SIZES,
    logger,
    make_detection,
    read_json,
)
from fiftyone import ViewField as F
from review_results import review_rows


def import_results(dataset):
    """Imports per-model TP/FP/FN validation results into the dataset.

    For each run in ``EVAL_RUNS`` with a local evaluation, adds one
    :class:`fiftyone.core.labels.Detections` field per result type, saves
    review views, and updates the App color scheme. Runs whose version
    matches ``dataset.info["val_results"]`` and whose result fields all
    exist are skipped.

    Args:
        dataset: a :class:`fiftyone.core.dataset.Dataset`

    A model without a local run keeps its saved results, with a warning.

    Raises:
        FileNotFoundError: if no evaluation runs are mounted
        ValueError: if the validation split or an evaluation run does not
            match the expected data, or no model has any results
    """
    if not EVAL_DIR.is_dir() or not any(EVAL_DIR.iterdir()):
        raise FileNotFoundError(
            f"No evaluation runs are mounted at {EVAL_DIR}; check compose.yaml"
        )

    images, annotations = _load_val_annotations()
    val_view = dataset.match(F("split") == "val")
    sample_ids = _get_val_sample_ids(val_view, images)

    missing = []
    for number, model in EVAL_RUNS.items():
        run_dir = _find_eval_run(number)
        if run_dir is None:
            if model in dataset.info.get("val_results", {}):
                logger.warning(
                    "No local evaluation run-%03d for %s, keeping saved results",
                    number,
                    model,
                )
            else:
                logger.warning(
                    "No local evaluation run-%03d for %s and no saved results; "
                    "its fields and views are missing",
                    number,
                    model,
                )
                missing.append(model)
            continue

        record, expected_counts = _load_eval_run(run_dir, model)
        prefix = model.replace("-", "_") + "_"
        fields = {key: prefix + key for key in RESULT_COLORS}
        versions = dataset.info.get("val_results", {})
        version = [
            record[key]
            for key in ("id", "predictions_sha256", "matches_sha256")
        ]
        if versions.get(model) == version and all(
            dataset.has_sample_field(field) for field in fields.values()
        ):
            logger.info("Reusing %s", model)
            continue

        logger.info("Importing %s", run_dir.name)
        labels = _load_result_labels(
            run_dir, record, images, annotations, sample_ids
        )
        for key, labels_by_id in labels.items():
            num_boxes = sum(
                len(detections.detections)
                for detections in labels_by_id.values()
            )
            if num_boxes != expected_counts[key]:
                raise ValueError(
                    f"{model}: expected {expected_counts[key]} {key} boxes, found {num_boxes}"
                )

        for key, field in fields.items():
            if not dataset.has_sample_field(field):
                dataset.add_sample_field(
                    field,
                    fof.EmbeddedDocumentField,
                    embedded_doc_type=fol.Detections,
                )

            values = {
                sample_id: labels[key].get(sample_id)
                for sample_id in sample_ids.values()
            }
            dataset.set_values(
                field,
                values,
                key_field="id",
                expand_schema=False,
                progress=False,
            )

            count = val_view.count(field + ".detections")
            logger.info(
                "%s %d boxes in %d images", field, count, len(labels[key])
            )
            if count != expected_counts[key]:
                raise ValueError(
                    f"Expected {expected_counts[key]} {field} detections, found {count}"
                )

        _save_result_views(dataset, val_view, model, fields)
        _update_color_scheme(dataset, fields)
        dataset.info["val_results"] = {**versions, model: version}
        dataset.save()

    if len(missing) == len(EVAL_RUNS):
        raise ValueError(
            f"No validation results for any model in {EVAL_DIR}; check "
            "EVAL_RUNS in common.py and the folder pattern in _find_eval_run()"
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


def _find_eval_run(number):
    """Finds the local validation run directory with the given number.

    Args:
        number: the run number

    Returns:
        the run directory, or None if no local evaluation exists

    Raises:
        ValueError: if multiple matching runs exist
    """
    pattern = f"run-{number:03d}__*__val__ft__110_100k"
    run_dirs = list(EVAL_DIR.glob(pattern))
    if not run_dirs:
        return None

    if len(run_dirs) > 1:
        raise ValueError(
            f"Found multiple evaluation runs matching '{pattern}'"
        )

    return run_dirs[0]


def _load_eval_run(run_dir, model):
    """Loads and validates an evaluation run record.

    Args:
        run_dir: the run directory
        model: the expected model name

    Returns:
        a tuple of ``(record, fixed)``, where ``fixed`` holds the expected
        TP/FP/FN counts at the fixed thresholds

    Raises:
        ValueError: if the run does not match the expected evaluation
    """
    record = read_json(run_dir / "run.json")
    fixed = read_json(run_dir / "metrics.json")["fixed"]
    actual = (
        record["status"],
        record["model"],
        record["dataset"],
        record["split"],
        fixed["conf"],
        fixed["iou"],
    )
    expected = ("completed", model, EVAL_DATASET, "val", 0.25, 0.5)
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


def _save_result_views(dataset, val_view, model, fields):
    """Saves the combined and per-result review views of a model."""
    name = model.replace("_", "-")
    visible = ["split", "image_id", "video"]
    dataset.save_view(
        name,
        val_view.select_fields(visible + list(fields.values())),
        overwrite=True,
    )
    for key, field in fields.items():
        view = val_view.exists(field).select_fields(visible + [field])
        dataset.save_view(
            name + "-" + key, view, color=RESULT_COLORS[key], overwrite=True
        )


def _update_color_scheme(dataset, fields):
    """Sets the App colors of the given result fields."""
    scheme = dataset.app_config.color_scheme
    paths = set(fields.values())
    scheme.fields = [
        item for item in scheme.fields if item["path"] not in paths
    ] + [
        {"path": field, "fieldColor": RESULT_COLORS[key]}
        for key, field in fields.items()
    ]
