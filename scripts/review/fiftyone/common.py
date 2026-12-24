"""
Shared settings and helpers of the FiftyOne review App.

The other review modules import from this module, never from
``app``, so imports only point one way.
"""
import csv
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


# 검수표의 image_id는 이 110 train에만 대응한다.
def _annotation_hash(split):
    path = DATASET_DIR / "annotations" / f"{split}.json"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


TRAIN_HASH = _annotation_hash("train")
REVIEWED = TRAIN_HASH == "171222ca2287"
if not REVIEWED and TRAIN_HASH != "59ebc8dcd7ca":
    raise ValueError("The training labels do not match the 110 review tables")

# The mounted annotations determine the saved dataset, including on an old Compose mount.
VAL_HASH = _annotation_hash("val")
VERSIONS = {
    "98c2356d2ee3": ("", {"train": 70000, "val": 15000, "test": 15000}, 384035),
    "08c348e62996": ("-2split", {"train": 70000, "val": 30000}, 384035),
    "748a563912a4": ("-2split-v2", {"train": 70000, "val": 27389}, 375775),
}
if VAL_HASH not in VERSIONS:
    raise ValueError(f"Unknown 110 validation labels: {VAL_HASH}")
SUFFIX, SPLIT_SIZES, GT_COUNT = VERSIONS[VAL_HASH]
if REVIEWED:
    if SUFFIX != "-2split-v2":
        raise ValueError("Reviewed train requires the v2 validation split")
    SUFFIX, GT_COUNT = "-2split-v3", 375786
EVAL_DATASET = "detect-person-110-100k-640" + SUFFIX
# 과거 Run 검색 키는 유지하고 검수 등록·미디어는 표준 이름을 쓴다.
DATASET_NAME = {
    "": "aihub110-person-100k-long640-s3-v1",
    "-2split": "aihub110-person-100k-long640-s2-v1",
    "-2split-v2": "aihub110-person-100k-long640-filtered-s2-v1",
    "-2split-v3": "aihub110-person-100k-long640-reviewed-s2-v2",
}[SUFFIX]
IMAGE_DIR = Path("/data/processed/full") / DATASET_NAME / "images"
LABEL_COUNTS = {"ground_truth": GT_COUNT}
if not REVIEWED:
    LABEL_COUNTS.update(candidates=117827, added_v1=12)
PENDING_CASES = (477, 494, 535, 550)
RESULT_COLORS = {"tp": "#00cc66", "fp": "#ff3344", "fn": "#ffbf00"}

# The inputs the review dataset is built from. ``source_fingerprint()``
# hashes them so a saved dataset can be checked against them.
SOURCE_FILES = [
    *(DATASET_DIR / "annotations" / f"{split}.json" for split in SPLIT_SIZES),
]
if not REVIEWED:
    SOURCE_FILES.extend(AUDIT_DIR / name for name in ("groups.csv", "reviewed.csv", "delta.csv"))

# Optional training corrections leave the original COCO files untouched.
removed_path = AUDIT_DIR / "removed.csv"
if not REVIEWED and removed_path.is_file():
    SOURCE_FILES.append(removed_path)
    with removed_path.open(encoding="utf-8", newline="") as stream:
        LABEL_COUNTS["ground_truth"] -= sum(1 for _ in csv.DictReader(stream))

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
