"""
Shared settings and helpers of the FiftyOne review App.

The other review modules import from this module, never from
``app``, so imports only point one way.
"""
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


def read_json(path):
    """Reads the given JSON file."""
    return json.loads(path.read_bytes())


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
