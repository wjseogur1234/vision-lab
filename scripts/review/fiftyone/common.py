"""Shared helpers for the validation and training review apps."""
import json
import logging

import fiftyone.core.labels as fol

logger = logging.getLogger("fiftyone_review")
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
