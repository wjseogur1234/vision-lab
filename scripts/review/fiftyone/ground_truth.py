"""
Builds the persistent review dataset from the COCO export and audit CSVs.
"""
import csv
import json
from collections import defaultdict

import fiftyone as fo
import fiftyone.core.labels as fol
from common import logger, make_detection, read_json
from fiftyone import ViewField as F
from training import (
    AUDIT_DIR,
    DATASET_DIR,
    DATASET_NAME,
    IMAGE_DIR,
    LABEL_COUNTS,
    PENDING_CASES,
    REBUILD_COMMAND,
    REVIEWED,
    SPLIT_SIZES,
    source_fingerprint,
)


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

    fingerprint = source_fingerprint()
    dataset = fo.Dataset(staging_name)
    for split, num_samples in SPLIT_SIZES.items():
        logger.info("Importing %s", split)
        dataset.add_samples(
            _iter_samples(split), num_samples=num_samples, progress=False
        )
        logger.info("%s %d", split, len(dataset))

    _check_counts(dataset)

    tags = list(SPLIT_SIZES)
    tags.extend(["corrected"] if REVIEWED else ["pending-4", "added-v1", "votes-4plus"])
    for tag in tags:
        view = dataset.match_tags(tag)
        if tag == "votes-4plus":
            view = view.filter_labels("candidates", F("votes") >= 4)

        dataset.save_view(tag, view)
        logger.info("%s %d", tag, len(view))

    dataset.info["source"] = fingerprint
    dataset.save()
    dataset.name = DATASET_NAME
    dataset.persistent = True
    return dataset


def check_dataset(dataset):
    """Checks that a saved dataset was built from the current inputs.

    A saved dataset holds review tags and edits, so it is never rebuilt
    automatically. A dataset saved before fingerprints were recorded gets the
    current fingerprint once its counts match.

    Args:
        dataset: the saved :class:`fiftyone.core.dataset.Dataset`

    Raises:
        ValueError: if the inputs changed or a count does not match
    """
    fingerprint = source_fingerprint()
    saved = dataset.info.get("source")
    if saved is not None and saved != fingerprint:
        raise ValueError(
            f"The COCO export, audit CSVs or expected counts changed since "
            f"'{DATASET_NAME}' was built ({saved} -> {fingerprint}). "
            f"Rebuild it, which deletes review tags and edits: {REBUILD_COMMAND}"
        )

    _check_counts(dataset)
    if saved is None:
        logger.warning(
            "'%s' has no source fingerprint; recording the current inputs",
            DATASET_NAME,
        )
        dataset.info["source"] = fingerprint
        dataset.save()


def _check_counts(dataset):
    """Checks the split sizes and label counts of the dataset.

    Raises:
        ValueError: if a count does not match the expected value
    """
    if len(dataset) != sum(SPLIT_SIZES.values()):
        raise ValueError(
            f"Expected {sum(SPLIT_SIZES.values())} samples, found {len(dataset)}. "
            f"Rebuild: {REBUILD_COMMAND}"
        )

    for field, expected in LABEL_COUNTS.items():
        count = dataset.count(field + ".detections")
        logger.info("%s %d", field, count)
        if count != expected:
            raise ValueError(
                f"Expected {expected} {field} detections, found {count}. "
                f"Rebuild: {REBUILD_COMMAND}"
            )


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
    coco = read_json(DATASET_DIR / "annotations" / f"{split}.json")
    num_images = len(coco["images"])
    if num_images != SPLIT_SIZES[split]:
        raise ValueError(
            f"Expected {SPLIT_SIZES[split]} {split} images, found {num_images}"
        )

    removed = set()
    if not REVIEWED and split == "train" and (AUDIT_DIR / "removed.csv").is_file():
        removed = {
            (int(row["image_id"]), int(row["annotation_id"]))
            for row in _read_audit_rows("removed.csv")
        }

    boxes = defaultdict(list)
    for ann in coco["annotations"]:
        key = (ann["image_id"], ann["id"])
        if key in removed:
            removed.remove(key)
            continue
        boxes[ann["image_id"]].append(ann)

    if removed:
        raise ValueError(f"Unknown training annotations in removed.csv: {removed}")

    if not REVIEWED and split == "train":
        candidates, fixes = _load_train_audit()
    else:
        candidates, fixes = {}, {}

    for image in coco["images"]:
        image_id = image["id"]
        width, height = image["width"], image["height"]
        filepath = IMAGE_DIR / image["file_name"]
        if not filepath.is_file():
            raise FileNotFoundError(filepath)

        image_boxes = boxes.pop(image_id, [])
        ground_truth = [
            make_detection(ann["bbox"], width, height, coco_id=ann["id"])
            for ann in image_boxes
        ]

        tags = [split]
        if REVIEWED:
            if split == "train" and any(275375 <= a["id"] <= 275386 for a in image_boxes):
                tags.append("corrected")
            yield fo.Sample(
                filepath=str(filepath),
                tags=tags,
                split=split,
                image_id=image_id,
                video=filepath.parent.name,
                metadata=fo.ImageMetadata(width=width, height=height),
                ground_truth=fol.Detections(detections=ground_truth),
            )
            continue
        predictions = []
        for box, votes, case in candidates.get(image_id, []):
            predictions.append(
                make_detection(box, width, height, votes=votes, case_no=case)
            )
            new_tags = []
            if case in PENDING_CASES:
                new_tags += ["pending-4", f"case-{case}"]
            if votes >= 4:
                new_tags.append("votes-4plus")
            # 한 이미지에 후보 상자가 여럿이어도 같은 태그는 한 번만 붙인다.
            tags.extend(tag for tag in new_tags if tag not in tags)

        added = []
        fix = fixes.get(image_id)
        if fix is not None:
            tags.append("added-v1")
            added.append(
                make_detection(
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
            f"{sum(len(anns) for anns in boxes.values())} {split} "
            "annotations reference unknown images"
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
