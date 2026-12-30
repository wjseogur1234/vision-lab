"""
Attaches per-model TP/FP/FN validation results to the review dataset.
"""
import os
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import fiftyone.core.fields as fof
import fiftyone.core.labels as fol
import fiftyone.core.utils as fou
from common import (
    DATASET_DIR,
    EVAL_DATASET,
    IMAGE_DIR,
    RESULT_COLORS,
    SPLIT_SIZES,
    VAL_HASH,
    logger,
    make_detection,
    read_json,
)
from fiftyone import ViewField as F
from review_results import (
    allocate_views,
    comparison_selections,
    evaluation_metadata,
    find_review_runs,
    matches_release,
    result_dir,
    review_record,
    review_release,
    review_rows,
)
from run_catalog import listings, project_review

from tracking import review_links


def _assign_views(dataset, version, previous):
    def owned(name):
        text = dataset.get_saved_view_info(name).get("description") or ""
        return "Run ID " + version["run_id"] in text.splitlines()

    version["views"] = allocate_views(
        version, previous, dataset.list_saved_views(), fou.to_slug, owned=owned
    )
    return (previous or {}).get("views", {})


def _save_view(dataset, name, view, metadata, *, legacy=None, color=None):
    """Rename owned views in place. Keep custom filters, comments and colors."""
    if dataset.has_saved_view(name):
        return
    model = metadata.get("model") or " → ".join(
        metadata["sources"][side]["model_id"] for side in ("run_a", "run_b")
    )
    details = [model, metadata.get("experiment_name"), "Run ID " + metadata["run_id"]]
    if metadata.get("mlflow_run_id"):
        details.append("MLflow Run ID " + metadata["mlflow_run_id"])
    description = "\n".join(filter(None, details))
    if legacy and dataset.has_saved_view(legacy):
        info = dataset.get_saved_view_info(legacy)
        if ("Run ID " + metadata["run_id"] in (info.get("description") or "").splitlines()
                or dataset.load_saved_view(legacy) == view):
            update = {"name": name}
            if not info.get("description"):
                update["description"] = description
            dataset.update_saved_view_info(legacy, update)
            return
        logger.warning("Keeping modified saved view %s", legacy)
    dataset.save_view(name, view, description=description, color=color, overwrite=False)


def _link_views(dataset, version, kind, listing, uri):
    """Publish only saved views that belong to the verified MLflow run."""
    mid = version.get("mlflow_run_id")
    run = listing.get(mid)
    if (not run or run["local_id"] != version["run_id"] or run["kind"] != kind
            or not run["finished"] or run["invalid"]):
        return
    eid = run["experiment_id"]
    url = review_links.run_url(eid, mid)
    slugs = {}
    for key, name in version["views"].items():
        info = dataset.get_saved_view_info(name)
        old = info.get("description") or ""
        title = run["experiment_name"] or version["experiment_name"]
        description = review_links.view_description(old, version, title, url)
        if old != description:
            dataset.update_saved_view_info(name, {"description": description})
        slugs[key] = fou.to_slug(name)
    line = review_links.menu(dataset.name, slugs)
    if review_links.sync_menu(uri, version, kind, eid, line):
        logger.info("Linked %d saved views to MLflow %s", len(slugs), mid)


def _attach_labels(dataset, val_view, labels, expected, sample_ids, version):
    """Verify counts before writing missing fields, leaving saved labels intact."""
    uid = version["run_id"]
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
        (version["prediction_field"], predictions, expected["tp"] + expected["fp"]),
        (version["missed_field"], labels["fn"], expected["fn"]),
    ):
        if dataset.has_sample_field(field):
            continue
        dataset.add_sample_field(
            field, fof.EmbeddedDocumentField, embedded_doc_type=fol.Detections,
        )
        dataset.set_values(
            field, {sid: data.get(sid) for sid in sample_ids.values()},
            key_field="id", expand_schema=False, progress=False,
        )
        if val_view.count(field + ".detections") != count:
            raise ValueError(f"Unexpected count for {field}")


def _evaluation_views(dataset, val_view, version, legacy):
    visible = ["split", "image_id", "video", "ground_truth"]
    pred, missed = version["prediction_field"], version["missed_field"]
    names = version["views"]
    view = val_view.select_fields(visible + [pred, missed])
    _save_view(dataset, names["all"], view, version, legacy=legacy.get("all"))
    for result, color in RESULT_COLORS.items():
        if result == "fn":
            subset = val_view.exists(missed).select_fields(visible + [missed])
        else:
            subset = val_view.filter_labels(pred, F("result") == result)
            subset = subset.select_fields(visible + [pred])
        _save_view(dataset, names[result], subset, version, legacy=legacy.get(result), color=color)


def _comparison_views(dataset, val_view, sample_ids, root, release=None):
    for version, fields, groups in comparison_selections(
        root, EVAL_DATASET, VAL_HASH, dataset.info.get("evaluations", {}), release=release,
    ):
        uid = version["run_id"]
        records = dataset.info.get("comparisons", {})
        previous = records.get(uid)
        old_views = _assign_views(dataset, version, previous)
        for category, ids in groups.items():
            name = version["views"][category]
            view = val_view.select([sample_ids[i] for i in ids], ordered=True)
            view = view.select_fields(["split", "image_id", "video", "ground_truth", *fields])
            _save_view(dataset, name, view, version, legacy=old_views.get(category))
        if previous != version:
            dataset.info["comparisons"] = {**records, uid: version}
            dataset.save()
        yield version


def import_results(dataset, release=None):
    """MLflow가 게시한 평가를 읽고 임시 링크만 제거한다."""
    uri = os.environ["MLFLOW_TRACKING_URI"]
    with TemporaryDirectory(prefix="review-") as temporary:
        root = Path(temporary)
        project_review(root, uri, Path("/mlflow-artifacts"))
        imported = _import_results(dataset, root, release)
        if not imported:
            return
        try:
            listing = listings(uri)
        except (OSError, KeyError, ValueError):
            logger.exception("MLflow link lookup failed. Retry at next startup")
            return
        for kind, version in imported:
            try:
                _link_views(dataset, version, kind, listing, uri)
            except (OSError, KeyError, ValueError):
                logger.exception("MLflow link deferred for %s", version["run_id"])


def _import_results(dataset, root, release):
    release = review_release(release, Path("/registry/run-inputs.csv"))
    selected = [s.strip() for s in os.getenv("REVIEW_RUNS", "").split(",") if s.strip()]
    runs = find_review_runs(
        root, EVAL_DATASET, VAL_HASH, SPLIT_SIZES["val"], selected, release=release,
    )
    tracking = {
        **dataset.info.get("run_tracking", {}),
        "version": 2, "task": "detect", "dataset_name": EVAL_DATASET,
        "annotation_sha256": VAL_HASH, "split": "val", "ground_truth": "ground_truth",
        "run_id": "local UUID", "source": "matches.jsonl",
        "view_naming": "model-checkpoint",
    }
    if dataset.info.get("run_tracking") != tracking:
        dataset.info["run_tracking"] = tracking
        dataset.save()
    if not runs:
        logger.info("No matching MLflow validation results for %s", EVAL_DATASET)
        return

    images, annotations = _load_val_annotations()
    val_view = dataset.match(F("split") == "val")
    sample_ids = _get_val_sample_ids(val_view, images)
    logger.info("MLflow · %d matching validation runs for %s", len(runs), EVAL_DATASET)
    imported = []
    for index, run_dir in enumerate(runs.values(), start=1):
        logger.info("MLflow · %d/%d %s", index, len(runs), run_dir.name)
        record, expected = _load_eval_run(run_dir, release)
        uid = record["id"]
        key = "eval_" + uid[:8]
        versions = dataset.info.get("evaluations", {})
        previous = versions.get(key)
        version = evaluation_metadata(run_dir, record, expected)
        legacy = _assign_views(dataset, version, previous)
        fields = (version["prediction_field"], version["missed_field"])
        if previous is None and any(dataset.has_sample_field(f) for f in fields):
            raise ValueError(f"Untracked fields for {key}")
        if previous is None or not all(dataset.has_sample_field(f) for f in fields):
            labels = _load_result_labels(run_dir, record, images, annotations, sample_ids)
            _attach_labels(dataset, val_view, labels, expected, sample_ids, version)
        if previous and "views" not in previous:
            base = record["model"].replace("_", "-") + "-" + uid[:8]
            legacy = {k: base if k == "all" else f"{base}-{k}" for k in version["views"]}
        _evaluation_views(dataset, val_view, version, legacy)
        if previous != version:
            dataset.info["evaluations"] = {**versions, key: version}
            dataset.save()
        imported.append(("eval", version))

    for version in _comparison_views(dataset, val_view, sample_ids, root, release):
        imported.append(("compare", version))
    return imported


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
        expected = IMAGE_DIR / images[image_id]["file_name"]
        if Path(filepath) != expected:
            raise ValueError(
                f"Unexpected filepath '{filepath}'; expected '{expected}'"
            )

    return sample_ids


def _load_eval_run(run_dir, release=None):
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
        matches_release(record, EVAL_DATASET, release),
        record["split"],
        fixed["conf"],
        fixed["iou"],
    )
    expected = ("completed", True, "val", 0.25, 0.5)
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
