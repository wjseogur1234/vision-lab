"""
Read-only review App for the AI Hub 110 person detection dataset.

Builds the persistent ``aihub-110-100k-640`` dataset from the mounted COCO
export and audit CSVs, attaches per-model TP/FP/FN validation results, and
launches the FiftyOne App.
"""
import csv
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import fiftyone as fo
import fiftyone.core.fields as fof
import fiftyone.core.labels as fol
from fiftyone import ViewField as F

from review_results import review_rows

logger = logging.getLogger(__name__)

DATASET_DIR = Path("/dataset")
AUDIT_DIR = Path("/audit")
EVAL_DIR = Path("/eval")

DATASET_NAME = "aihub-110-100k-640"
SPLIT_SIZES = {"train": 70000, "val": 15000, "test": 15000}
LABEL_COUNTS = {"ground_truth": 384035, "candidates": 117827, "added_v1": 12}
PENDING_CASES = (477, 494, 535, 550)

EVAL_DATASET = "detect-person-110-100k-640"
EVAL_RUNS = {
    22: "yolo9_p2-s",
    23: "dfine-s",
    24: "yolo9-s",
    25: "yolox-s",
    26: "rfdetr-s",
}
RESULT_COLORS = {"tp": "#00cc66", "fp": "#ff3344", "fn": "#ffbf00"}


def main():
    """Imports the dataset and validation results, then launches the App."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    if fo.dataset_exists(DATASET_NAME):
        dataset = fo.load_dataset(DATASET_NAME)
    else:
        dataset = import_dataset()

    if dataset.app_config.color_scheme is None:
        dataset.app_config.color_scheme = fo.ColorScheme(
            color_by="field",
            fields=[
                {"path": "ground_truth", "fieldColor": "#33ee55"},
                {"path": "candidates", "fieldColor": "#ffdc00"},
                {"path": "added_v1", "fieldColor": "#ff3333"},
            ],
        )
        dataset.save()

    import_results(dataset)
    logger.info("Ready %d %s", len(dataset), dataset.list_saved_views())

    session = fo.launch_app(
        dataset, address="0.0.0.0", port=5151, remote=True
    )
    session.wait(-1)


def import_dataset():
    """Imports all splits into a new persistent dataset.

    Samples are added to a staging dataset that is renamed and made
    persistent only after every label count has been verified, so an
    interrupted import never publishes a partial dataset. The staging dataset
    holds no user edits, so a leftover one is deleted.

    Returns:
        a :class:`fiftyone.core.dataset.Dataset`

    Raises:
        ValueError: if a split or label count does not match the expected
            value
    """
    staging_name = DATASET_NAME + "-importing"
    if fo.dataset_exists(staging_name):
        fo.delete_dataset(staging_name)

    dataset = fo.Dataset(staging_name)
    for split, num_samples in SPLIT_SIZES.items():
        logger.info("Importing %s", split)
        dataset.add_samples(
            _iter_samples(split), num_samples=num_samples, progress=False
        )
        logger.info("%s %d", split, len(dataset))

    for field, expected in LABEL_COUNTS.items():
        count = dataset.count(field + ".detections")
        logger.info("%s %d", field, count)
        if count != expected:
            raise ValueError(
                "Expected %d %s detections, found %d"
                % (expected, field, count)
            )

    for tag in [*SPLIT_SIZES, "pending-4", "added-v1", "votes-4plus"]:
        view = dataset.match_tags(tag)
        if tag == "votes-4plus":
            view = view.filter_labels("candidates", F("votes") >= 4)

        dataset.save_view(tag, view)
        logger.info("%s %d", tag, len(view))

    dataset.name = DATASET_NAME
    dataset.persistent = True
    return dataset


def import_results(dataset):
    """Imports per-model TP/FP/FN validation results into the dataset.

    For each run in ``EVAL_RUNS`` with a local evaluation, adds one
    :class:`fiftyone.core.labels.Detections` field per result type, saves
    review views, and updates the App color scheme. Runs whose version
    matches ``dataset.info["val_results"]`` are skipped.

    Args:
        dataset: a :class:`fiftyone.core.dataset.Dataset`

    Raises:
        ValueError: if the validation split or an evaluation run does not
            match the expected data
    """
    images, annotations = _load_val_annotations()
    val_view = dataset.match(F("split") == "val")
    sample_ids = _get_val_sample_ids(val_view, images)

    for number, model in EVAL_RUNS.items():
        run_dir = _find_eval_run(number)
        if run_dir is None:
            logger.info(
                "No local evaluation for %s, leaving saved data unchanged",
                model,
            )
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
                    "%s: expected %d %s boxes, found %d"
                    % (model, expected_counts[key], key, num_boxes)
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
                    "Expected %d %s detections, found %d"
                    % (expected_counts[key], field, count)
                )

        _save_result_views(dataset, val_view, model, fields)
        _update_color_scheme(dataset, fields)
        dataset.info["val_results"] = {**versions, model: version}
        dataset.save()


def _iter_samples(split):
    """Yields the samples of the given COCO split.

    Args:
        split: the split name, a key of ``SPLIT_SIZES``

    Returns:
        a generator of :class:`fiftyone.core.sample.Sample` instances

    Raises:
        FileNotFoundError: if an image file is missing
        ValueError: if the split size or annotations are unexpected
    """
    coco = _read_json(DATASET_DIR / "annotations" / f"{split}.json")
    num_images = len(coco["images"])
    if num_images != SPLIT_SIZES[split]:
        raise ValueError(
            "Expected %d %s images, found %d"
            % (SPLIT_SIZES[split], split, num_images)
        )

    boxes = defaultdict(list)
    for ann in coco["annotations"]:
        boxes[ann["image_id"]].append(ann)

    if split == "train":
        candidates, fixes = _load_train_audit()
    else:
        candidates, fixes = {}, {}

    for image in coco["images"]:
        image_id = image["id"]
        width, height = image["width"], image["height"]
        filepath = DATASET_DIR / "images" / image["file_name"]
        if not filepath.is_file():
            raise FileNotFoundError(filepath)

        ground_truth = [
            _make_detection(ann["bbox"], width, height, coco_id=ann["id"])
            for ann in boxes.pop(image_id, [])
        ]

        tags = [split]
        predictions = []
        for box, votes, case in candidates.get(image_id, []):
            predictions.append(
                _make_detection(box, width, height, votes=votes, case_no=case)
            )
            if case in PENDING_CASES:
                tags.extend(["pending-4", f"case-{case}"])

            if votes >= 4 and "votes-4plus" not in tags:
                tags.append("votes-4plus")

        added = []
        fix = fixes.get(image_id)
        if fix is not None:
            tags.append("added-v1")
            added.append(
                _make_detection(
                    json.loads(fix["bbox"]),
                    width,
                    height,
                    case_no=int(fix["case"]),
                )
            )

        yield fo.Sample(
            filepath=str(filepath),
            tags=tags,
            split=split,
            image_id=image_id,
            video=filepath.parent.name,
            metadata=fo.ImageMetadata(width=width, height=height),
            ground_truth=fol.Detections(detections=ground_truth),
            candidates=fol.Detections(detections=predictions),
            added_v1=fol.Detections(detections=added),
        )

    if boxes:
        raise ValueError(
            "%d %s annotations reference unknown images"
            % (sum(len(anns) for anns in boxes.values()), split)
        )


def _load_train_audit():
    """Loads the train audit candidates and accepted fixes.

    Returns:
        a tuple of

        -   a dict mapping image IDs to lists of ``(box, votes, case_no)``
            candidate tuples
        -   a dict mapping image IDs to accepted fix rows
    """
    reviewed = {
        row["group"]: int(row["n"])
        for row in _read_audit_rows("reviewed.csv")
    }

    candidates = defaultdict(list)
    for row in _read_audit_rows("groups.csv"):
        box = [float(row[key]) for key in "xywh"]
        candidates[int(row["image_id"])].append(
            (box, int(row["votes"]), reviewed.get(row["group"]))
        )

    fixes = {
        int(row["image_id"]): row for row in _read_audit_rows("delta.csv")
    }
    return candidates, fixes


def _read_audit_rows(filename):
    """Yields the rows of the given audit CSV as dicts."""
    with (AUDIT_DIR / filename).open() as stream:
        yield from csv.DictReader(stream)


def _read_json(path):
    """Reads the given JSON file."""
    return json.loads(path.read_bytes())


def _make_detection(box, width, height, **attributes):
    """Creates a person detection from a COCO ``[x, y, w, h]`` box.

    Args:
        box: the absolute ``[x, y, w, h]`` box in pixels
        width: the image width in pixels
        height: the image height in pixels
        **attributes: additional label attributes

    Returns:
        a :class:`fiftyone.core.labels.Detection`
    """
    x, y, w, h = map(float, box)
    return fol.Detection(
        label="person",
        bounding_box=[x / width, y / height, w / width, h / height],
        **attributes,
    )


def _load_val_annotations():
    """Loads the validation COCO images and boxes.

    Returns:
        a tuple of

        -   a dict mapping image IDs to COCO image dicts
        -   a dict mapping image IDs to dicts of annotation ID to bbox
    """
    coco = _read_json(DATASET_DIR / "annotations" / "val.json")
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
                "Unexpected filepath '%s'; expected '%s'"
                % (filepath, expected)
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
            "Found multiple evaluation runs matching '%s'" % pattern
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
    record = _read_json(run_dir / "run.json")
    fixed = _read_json(run_dir / "metrics.json")["fixed"]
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
            "Unexpected evaluation run '%s': %s != %s"
            % (run_dir, actual, expected)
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
                    _make_detection(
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


if __name__ == "__main__":
    main()
