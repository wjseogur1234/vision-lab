"""Poll MLflow and isolate each published run. One worker owns all result writes."""

import json
import logging
import os
import re
import time
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory

from run_catalog import REVIEW_FILES, listings, project_review_run

logger = logging.getLogger("fiftyone_review")


def load_history(path, runs):
    """Freeze completed publications once, after a successful paginated MLflow read."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        entries = {mid: item["local_id"] for mid, item in runs.items()
                   if item["kind"] in REVIEW_FILES and item["finished"]}
        with TemporaryDirectory(dir=path.parent) as temp:
            tmp = Path(temp) / path.name
            tmp.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")
            try:
                os.link(tmp, path)
            except FileExistsError:
                pass
        logger.info("MLflow · saved historical publication IDs in %s", path)
    baseline = json.loads(path.read_bytes())
    if not isinstance(baseline, dict) or any(
        not re.fullmatch("[0-9a-f]{32}", mid) or not isinstance(uid, str) or not uid
        for mid, uid in baseline.items()
    ):
        raise ValueError(f"Invalid review history: {path}")
    return baseline


def _select(runs, history, registered=()):
    """A tag opts a historical run in. It never restricts future evaluations."""
    old = set(history.values())
    deferred = {}
    active = {}
    for mid, item in runs.items():
        if ((mid in history or item["local_id"] in old)
                and mid not in registered and not item.get("review_selected")):
            if item["kind"] == "eval":
                deferred[item["local_id"]] = (mid, item)
        else:
            active[mid] = item
    return active, deferred


def _dependencies(ids, ready, deferred):
    """An unrelated model finishing must not invalidate every comparison."""
    return tuple(
        (uid, uid in ready, deferred[uid][0] if uid in deferred else None,
         deferred[uid][1]["manifest"] if uid in deferred else None)
        for uid in ids
    )


def synchronize(
    uri, store, known, apply, *, revision=None, history_path=None, on_status=None, registered=(),
):
    """Apply new evaluation runs first. Only acknowledge successful imports.

    A single bad artifact cannot block the rest. An incomplete comparison is
    retried once both of its evaluations are available on the same dataset.
    """
    published = listings(uri)
    history = load_history(history_path, published) if history_path is not None else None
    runs = {
        mid: run for mid, run in published.items()
        if run["kind"] in REVIEW_FILES and run["finished"] and not run["invalid"]
    }

    def report(mid, item, status):
        if on_status is not None:
            try:
                on_status(uri, mid, item, status)
            except (OSError, HTTPException, ValueError, KeyError, TypeError):
                # A failed tag update is retried independently of expensive sample imports.
                logger.exception("MLflow · status update failed %s", mid)

    deferred = {}
    if history is not None:
        active, deferred = _select(runs, history, registered)
        for mid in runs.keys() - active.keys():
            report(mid, runs[mid], "pending_selection")
        runs = active
    for mid in known.keys() - runs.keys():
        del known[mid]
    ready = set()
    for mid, run in sorted(runs.items(), key=lambda entry: entry[1]["kind"] != "eval"):
        previous, imported, retry = known.get(mid, (None, None, 0))
        dependencies = None
        if history is not None and run["kind"] == "compare":
            sources = tuple(dep[0] for dep in previous[-1]) if previous and previous[-1] else ()
            dependencies = _dependencies(sources, ready, deferred)
            run = dict(run, deferred=deferred, source_ids=sources)
        signature = (
            run["manifest"], run["local_id"], run["experiment_id"], run["experiment_name"],
            run["kind"], run["artifact_uri"], revision, dependencies,
        )
        try:
            if previous == signature and retry > time.monotonic():
                continue
            # A concurrent MLflow publisher may have rewritten the generated menu.
            if previous != signature or imported is None or (imported and not run["linked"]):
                with TemporaryDirectory(prefix="review-") as temporary:
                    path = project_review_run(Path(temporary), store, mid, run)
                    imported = apply(path, run, ready) if path else False
                # None denotes a missing prerequisite, e.g. a comparison awaiting an eval.
                if imported is None:
                    report(mid, run, "waiting")
                    continue
                if dependencies is not None:
                    state = _dependencies(run["source_ids"], ready, deferred)
                    signature = (*signature[:-1], state)
                known[mid] = (signature, imported, 0)
            report(mid, run, "linked" if imported else "excluded")
            if run["kind"] == "eval" and known[mid][1]:
                ready.add(run["local_id"])
        except Exception:
            # A corrupt large artifact must not monopolize every poll.
            known[mid] = (signature, None, time.monotonic() + 60)
            logger.exception("MLflow · retry %s in 60s", mid)
            report(mid, run, "error")
