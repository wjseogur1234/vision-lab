"""Poll MLflow and isolate each published run. One worker owns all result writes."""

import logging
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from run_catalog import REVIEW_FILES, listings, project_review_run

logger = logging.getLogger("fiftyone_review")


def synchronize(uri, store, known, apply, *, revision=None):
    """Apply new evaluation runs first. Only acknowledge successful imports.

    A single bad artifact cannot block the rest. An incomplete comparison is
    retried once both of its evaluations are available on the same dataset.
    """
    runs = {
        mid: run for mid, run in listings(uri).items()
        if run["kind"] in REVIEW_FILES and run["finished"] and not run["invalid"]
    }
    for mid in known.keys() - runs.keys():
        del known[mid]
    ready = set()
    for mid, run in sorted(runs.items(), key=lambda entry: entry[1]["kind"] != "eval"):
        signature = (
            run["manifest"], run["local_id"], run["experiment_id"], run["experiment_name"],
            run["kind"], run["artifact_uri"], revision,
        )
        try:
            previous, imported, retry = known.get(mid, (None, None, 0))
            if previous == signature and retry > time.monotonic():
                continue
            # A concurrent MLflow publisher may have rewritten the generated menu.
            if previous != signature or imported is None or (imported and not run["linked"]):
                with TemporaryDirectory(prefix="review-") as temporary:
                    path = project_review_run(Path(temporary), store, mid, run)
                    imported = apply(path, run, ready) if path else False
                # None denotes a missing prerequisite, e.g. a comparison awaiting an eval.
                if imported is None:
                    continue
                known[mid] = (signature, imported, 0)
            if run["kind"] == "eval" and known[mid][1]:
                ready.add(run["local_id"])
        except Exception:
            # A corrupt large artifact must not monopolize every poll.
            known[mid] = (signature, None, time.monotonic() + 60)
            logger.exception("MLflow · retry %s in 60s", mid)
