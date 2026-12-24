"""
Review App over read-only inputs for the AI Hub 110 person detection dataset.

Builds the persistent per-version dataset from the mounted COCO
export and audit CSVs, attaches per-model TP/FP/FN validation results, and
launches the FiftyOne App.

Runs in the ``fiftyone`` Compose service rather than ``lab``. Settings such
as the dataset name, expected counts, and validation hash live in
``common.py``.

A saved dataset is reused only while its inputs are unchanged. Pass
``--rebuild`` to delete it, including review tags and edits, and import it
again.
"""
import argparse
import logging
import sys
from threading import Thread

import fiftyone as fo
from catalog import watch_catalog
from common import DATASET_NAME, LABEL_COUNTS, logger
from ground_truth import check_dataset, import_dataset
from results import import_results


def main():
    """Imports the dataset and validation results, then launches the App."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="delete the saved dataset, including review tags, and import it again",
    )
    args = parser.parse_args()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    if args.rebuild and fo.dataset_exists(DATASET_NAME):
        logger.warning("Deleting '%s' to rebuild it", DATASET_NAME)
        fo.delete_dataset(DATASET_NAME)

    if fo.dataset_exists(DATASET_NAME):
        dataset = fo.load_dataset(DATASET_NAME)
        check_dataset(dataset)
    else:
        dataset = import_dataset()

    if dataset.app_config.color_scheme is None:
        dataset.app_config.color_scheme = fo.ColorScheme(
            color_by="field",
            fields=[
                {"path": field, "fieldColor": color}
                for field, color in (
                    ("ground_truth", "#33ee55"),
                    ("candidates", "#ffdc00"),
                    ("added_v1", "#ff3333"),
                )
                if field in LABEL_COUNTS
            ],
        )
        dataset.save()

    import_results(dataset)
    logger.info("Ready %d %s", len(dataset), dataset.list_saved_views())

    session = fo.launch_app(
        dataset, address="0.0.0.0", port=5151, remote=True
    )
    Thread(target=watch_catalog, daemon=True).start()
    session.wait(-1)


if __name__ == "__main__":
    main()
