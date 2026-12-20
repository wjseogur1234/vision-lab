"""
Shared settings and helpers of the FiftyOne review App.

The other review modules import from this module, never from
``app``, so imports only point one way.
"""
import hashlib
import json
import logging
from pathlib import Path

import fiftyone.core.labels as fol

# All review modules log through this logger; ``app.main()`` adds its
# handler.
logger = logging.getLogger("fiftyone_review")

DATASET_DIR = Path("/dataset")
AUDIT_DIR = Path("/audit")
EVAL_DIR = Path("/eval")

LEGACY = (DATASET_DIR / "annotations/test.json").is_file()
SUFFIX = "" if LEGACY else "-2split"
DATASET_NAME = "aihub-110-100k-640" + SUFFIX
SPLIT_SIZES = (
    {"train": 70000, "val": 15000, "test": 15000}
    if LEGACY else {"train": 70000, "val": 30000}
)
LABEL_COUNTS = {"ground_truth": 384035, "candidates": 117827, "added_v1": 12}
PENDING_CASES = (477, 494, 535, 550)

EVAL_DATASET = "detect-person-110-100k-640" + SUFFIX
LEGACY_RUNS = {
    22: "yolo9_p2-s",
    23: "dfine-s",
    24: "yolo9-s",
    25: "yolox-s",
    26: "rfdetr-s",
}
# 기존 15,000장 결과는 통합 val에 연결하지 않는다.
EVAL_RUNS = LEGACY_RUNS if LEGACY else {}
RESULT_COLORS = {"tp": "#00cc66", "fp": "#ff3344", "fn": "#ffbf00"}

# The inputs the review dataset is built from. ``source_fingerprint()``
# hashes them so a saved dataset can be checked against them.
SOURCE_FILES = [
    *(DATASET_DIR / "annotations" / f"{split}.json" for split in SPLIT_SIZES),
    *(AUDIT_DIR / name for name in ("groups.csv", "reviewed.csv", "delta.csv")),
]

REBUILD_COMMAND = (
    "docker compose stop fiftyone && docker compose --profile review run --rm "
    "--service-ports fiftyone python /review/app.py --rebuild"
)


def read_json(path):
    """Reads the given JSON file."""
    return json.loads(path.read_bytes())


def source_fingerprint():
    """Hashes the source files and the expected counts.

    Returns:
        the first 12 hex digits of the SHA-256 digest
    """
    digest = hashlib.sha256()
    settings = {
        "splits": SPLIT_SIZES,
        "labels": LABEL_COUNTS,
        "pending": PENDING_CASES,
    }
    digest.update(json.dumps(settings, sort_keys=True).encode())
    for path in SOURCE_FILES:
        digest.update(str(path).encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)

    return digest.hexdigest()[:12]


def make_detection(box, width, height, **attributes):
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
