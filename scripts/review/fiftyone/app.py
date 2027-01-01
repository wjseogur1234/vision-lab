"""
Review App over read-only inputs for the AI Hub 110 person detection dataset.

Builds the persistent per-version dataset from the mounted COCO
export and audit CSVs, attaches per-model TP/FP/FN validation results, and
launches the FiftyOne App.

Runs in the ``fiftyone`` Compose service rather than ``lab``. Settings such
as the dataset name, expected counts, and validation hash live in
``training.py``. The validation-only worker does not load these settings.

A saved dataset is reused only while its inputs are unchanged. Pass
``--rebuild`` to delete it, including review tags and edits, and import it
again.
"""
import argparse
import logging
import os
import sys
from threading import Thread

import fiftyone as fo
from catalog import check_registration, registration, watch_catalog
from common import logger
from results import watch_results


def main():
    """Imports the dataset and validation results, then launches the App."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    startup = parser.add_mutually_exclusive_group()
    startup.add_argument(
        "--preserve-existing", action="store_true",
        help="기존 등록을 그대로 열고 자동 보강과 결과 가져오기를 건너뜁니다.",
    )
    startup.add_argument(
        "--rebuild",
        action="store_true",
        help="delete the saved dataset, including review tags, and import it again",
    )
    startup.add_argument(
        "--validation-only", action="store_true",
        help="등록된 val 평가와 비교만 동기화하고 학습 검수본은 열지 않습니다.",
    )
    args = parser.parse_args()
    if args.preserve_existing:
        # 서버에서 열거나 다시 읽을 때 SDK가 last_loaded_at을 갱신하지 않도록 한다.
        os.environ["FIFTYONE_SERVER"] = "1"

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    if args.validation_only:
        # Establish the embedded DB before forking the server so it inherits the
        # same port. A dataset-free launch and the worker can otherwise race.
        logger.info("Validation collections: %s", fo.list_datasets())
        session = fo.launch_app(address="0.0.0.0", port=5151, remote=True)
        Thread(target=watch_results, args=(session,), kwargs={"validation": True},
               daemon=True).start()
        session.wait(-1)
        return

    from ground_truth import check_dataset, import_dataset
    from training import DATASET_NAME, LABEL_COUNTS

    row = registration(DATASET_NAME)
    if (args.preserve_existing or row and row.get("fiftyone")) and (
        args.rebuild or not fo.dataset_exists(DATASET_NAME)
    ):
        raise ValueError("등록한 검수본은 복구 지점에서 복원하세요.")
    if args.rebuild and fo.dataset_exists(DATASET_NAME):
        logger.warning("Deleting '%s' to rebuild it", DATASET_NAME)
        fo.delete_dataset(DATASET_NAME)

    if fo.dataset_exists(DATASET_NAME):
        dataset = fo.load_dataset(DATASET_NAME)
        check_registration(dataset, row)
        if args.preserve_existing and not dataset.info.get("source"):
            raise ValueError("기존 검수본의 원본 지문이 필요합니다.")
        check_dataset(dataset)
    else:
        dataset = import_dataset()

    if not args.preserve_existing and dataset.app_config.color_scheme is None:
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

    logger.info("Ready %d %s", len(dataset), dataset.list_saved_views())

    session = fo.launch_app(
        dataset, address="0.0.0.0", port=5151, remote=True
    )
    Thread(target=watch_catalog, args=(args.preserve_existing,), daemon=True).start()
    if not args.preserve_existing:
        Thread(target=watch_results, args=(session,), daemon=True).start()
    session.wait(-1)


if __name__ == "__main__":
    main()
