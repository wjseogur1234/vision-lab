"""
Attaches per-model TP/FP/FN validation results to the review dataset.
"""
import hashlib
import os
import time
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory

import fiftyone.core.fields as fof
import fiftyone.core.labels as fol
import fiftyone.core.utils as fou
from catalog import REGISTRY, ROOT, check_registration, registration
from common import RESULT_COLORS, logger, make_detection, read_json
from fiftyone import ViewField as F
from review_results import (
    allocate_views,
    case_selections,
    comparison_selections,
    evaluation_metadata,
    find_review_runs,
    matches_release,
    review_record,
    review_release,
    review_rows,
)
from run_catalog import project_review_run
from sidebar import ReviewFilters
from sync import synchronize
from target import ReviewTarget

from tracking import review_links

RUN_INPUTS = Path("/registry/run-inputs.csv")
STORE = Path("/mlflow-artifacts")


def _assign_views(dataset, version, previous):
    def owned(name):
        text = dataset.get_saved_view_info(name).get("description") or ""
        return "Run ID " + version["run_id"] in text.splitlines()

    version["views"] = allocate_views(
        version, previous, dataset.list_saved_views(), fou.to_slug, owned=owned
    )
    return (previous or {}).get("views", {})


def _save_view(dataset, name, view, metadata, *, legacy=None, color=None):
    """Rename owned views in place. Keep custom filters, comments and colors."""
    if dataset.has_saved_view(name):
        return
    model = metadata.get("model") or " → ".join(
        metadata["sources"][side]["model_id"] for side in ("run_a", "run_b")
    )
    details = [model, metadata.get("experiment_name"), "Run ID " + metadata["run_id"]]
    if metadata.get("mlflow_run_id"):
        details.append("MLflow Run ID " + metadata["mlflow_run_id"])
    description = "\n".join(filter(None, details))
    if legacy and dataset.has_saved_view(legacy):
        info = dataset.get_saved_view_info(legacy)
        if ("Run ID " + metadata["run_id"] in (info.get("description") or "").splitlines()
                or dataset.load_saved_view(legacy) == view):
            update = {"name": name}
            if not info.get("description"):
                update["description"] = description
            dataset.update_saved_view_info(legacy, update)
            return
        logger.warning("Keeping modified saved view %s", legacy)
    dataset.save_view(name, view, description=description, color=color, overwrite=False)


def _link_views(dataset, version, run, uri):
    """Publish only saved views that belong to the verified MLflow run."""
    mid = version.get("mlflow_run_id")
    eid = run["experiment_id"]
    changed = False
    url = review_links.run_url(eid, mid)
    slugs = {}
    for key, name in version["views"].items():
        info = dataset.get_saved_view_info(name)
        old = info.get("description") or ""
        title = run["experiment_name"] or version["experiment_name"]
        description = review_links.view_description(old, version, title, url)
        if old != description:
            dataset.update_saved_view_info(name, {"description": description})
            changed = True
        slugs[key] = fou.to_slug(name)
    line = review_links.menu(dataset.name, slugs)
    return review_links.sync_menu(uri, version, run["kind"], eid, line) or changed


def _attach_labels(dataset, val_view, labels, expected, sample_ids, version, pending):
    """Verify counts before writing missing fields, leaving saved labels intact."""
    uid = version["run_id"]
    for name in RESULT_COLORS:
        count = sum(len(boxes.detections) for boxes in labels[name].values())
        if count != expected[name]:
            raise ValueError(f"{uid}: expected {expected[name]} {name} boxes, found {count}")

    combined = {}
    for name in ("tp", "fp"):
        for sample_id, boxes in labels[name].items():
            combined.setdefault(sample_id, []).extend(boxes.detections)
    predictions = {k: fol.Detections(detections=v) for k, v in combined.items()}
    for field, data, count in (
        (version["prediction_field"], predictions, expected["tp"] + expected["fp"]),
        (version["missed_field"], labels["fn"], expected["fn"]),
    ):
        if field not in pending:
            continue
        if not dataset.has_sample_field(field):
            dataset.add_sample_field(
                field, fof.EmbeddedDocumentField, embedded_doc_type=fol.Detections,
            )
        dataset.set_values(
            field, {sid: data.get(sid) for sid in sample_ids.values()},
            key_field="id", expand_schema=False, progress=False,
        )
        if val_view.count(field + ".detections") != count:
            raise ValueError(f"Unexpected count for {field}")


def _evaluation_views(target, version, legacy, groups):
    dataset, view, visible = target.dataset, target.view, target.visible
    pred, missed = version["prediction_field"], version["missed_field"]
    names = version["views"]
    all_fields = visible + [pred, missed]
    _save_view(dataset, names["all"], view.select_fields(all_fields), version,
               legacy=legacy.get("all"))
    for result, color in RESULT_COLORS.items():
        if result == "fn":
            subset = view.exists(missed).select_fields(visible + [missed])
        else:
            subset = view.filter_labels(pred, F("result") == result)
            subset = subset.select_fields(visible + [pred])
        _save_view(dataset, names[result], subset, version, legacy=legacy.get(result), color=color)
    _ordered_views(target, version, legacy, groups, all_fields)


def _ordered_views(target, version, legacy, groups, fields):
    for key, ids in groups.items():
        ordered = target.view.select([target.sample_ids[i] for i in ids], ordered=True)
        _save_view(target.dataset, version["views"][key], ordered.select_fields(fields),
                   version, legacy=legacy.get(key))


def _evaluation(target, run, record):
    dataset = target.dataset
    if not find_review_runs(
        run.parent, record["dataset"], target.annotation_hash, len(target.images),
        release=target.release, split=target.split,
    ):
        return None
    expected = read_json(run / "metrics.json")["fixed"]
    groups = case_selections(run, target.images)
    key = "eval_" + record["id"][:8]
    versions = dataset.info.get("evaluations", {})
    previous = versions.get(key)
    version = evaluation_metadata(run, record, expected, groups)
    legacy = _assign_views(dataset, version, previous)
    fields = (version["prediction_field"], version["missed_field"])
    pending = dataset.info.get("pending_evaluations", {})
    # Persist ownership before writing the first field. Only our own unfinished
    # fields can be resumed after a service interruption.
    marker = {k: version[k] for k in ("run_id", "predictions_sha256", "matches_sha256")}
    if key in pending and pending[key]["source"] != marker:
        raise ValueError(f"Conflicting pending evaluation for {key}")
    missing = [f for f in fields if not dataset.has_sample_field(f)]
    if not previous and key not in pending and len(missing) != len(fields):
        raise ValueError(f"Untracked fields for {key}")
    if missing or key in pending:
        labels = _load_result_labels(run, record, target.images, target.annotations, target.sample_ids)
        if key not in pending:
            pending = {**pending, key: {"source": marker, "fields": missing}}
            dataset.info["pending_evaluations"] = pending
            dataset.save()
        _attach_labels(dataset, target.view, labels, expected, target.sample_ids, version,
                       pending[key]["fields"])
    if previous and "views" not in previous:
        base = record["model"].replace("_", "-") + "-" + record["id"][:8]
        legacy = {k: base if k == "all" else f"{base}-{k}" for k in ("all", *RESULT_COLORS)}
    changed = previous != version or any(
        not dataset.has_saved_view(name) for name in version["views"].values()
    )
    if changed:
        _evaluation_views(target, version, legacy, groups)
    if previous != version or key in pending:
        dataset.info["evaluations"] = {**versions, key: version}
        if key in pending:
            dataset.info["pending_evaluations"] = {k: v for k, v in pending.items() if k != key}
        dataset.save()
    return version, changed or bool(missing)


def _comparison(target, run, record, references=None):
    dataset = target.dataset
    selections = comparison_selections(
        run.parent, record["dataset"], target.annotation_hash,
        {**(references or {}), **dataset.info.get("evaluations", {})},
        release=target.release, split=target.split,
    )
    for version, fields, groups in selections:
        uid = version["run_id"]
        records = dataset.info.get("comparisons", {})
        previous = records.get(uid)
        old_views = _assign_views(dataset, version, previous)
        changed = previous != version or any(
            not dataset.has_saved_view(name) for name in version["views"].values()
        )
        if changed:
            visible = [f for f in fields if dataset.has_sample_field(f)]
            _ordered_views(target, version, old_views, groups, target.visible + visible)
        if previous != version:
            dataset.info["comparisons"] = {**records, uid: version}
            dataset.save()
        return version, changed
    return None


def _reference(mid, item, release, annotation):
    """Verify a comparison source without registering that historical evaluation."""
    with TemporaryDirectory(prefix="review-ref-") as temp:
        path = project_review_run(Path(temp), STORE, mid, item)
        if not path:
            raise ValueError(f"Missing comparison input {mid}")
        record = review_record(path / "run.json")
        if not find_review_runs(
            path.parent, record["dataset"], annotation, release["counts"]["val"], release=release,
        ):
            raise ValueError(f"Different comparison input {mid}")
        return evaluation_metadata(path, record, read_json(path / "metrics.json")["fixed"])


def _validation_result(run, record, item, ready, targets):
    """Gate all creation on a supported split, release identity and verified Run."""
    from validation import validation_target

    if record.get("split") != "val":
        return False
    ref = record["dataset"]
    release = review_release(registration(ref), RUN_INPUTS)
    if not release or not matches_release(record, ref, release):
        raise ValueError(f"Unverified validation release: {ref}")
    name = release["canonical_name"]
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError(f"Invalid validation release: {name}")
    raw = ROOT / "raw"
    annotation = hashlib.sha256((raw / name / "annotations/val.json").read_bytes()).hexdigest()[:12]
    if annotation != record.get("annotation_sha256"):
        raise ValueError(f"Different validation annotations for {ref}")
    references = {}
    if record["kind"] == "eval":
        if not find_review_runs(
            run.parent, ref, annotation, release["counts"]["val"], release=release,
        ):
            return False
        if not record.get("per_image_sha256") or not (run / "per_image.csv").is_file():
            raise ValueError(f"No per-image metrics for {record['id']}")
        build = record.get("metadata_build_hash")
        if build:
            path = raw / "metadata" / name / "build.json"
            if hashlib.sha256(path.read_bytes()).hexdigest()[:12] != build:
                raise ValueError(f"Different evaluation metadata for {ref}")
        for filename in ("predictions.json", "matches.jsonl", "per_image.csv"):
            with (run / filename).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()[:12]
            if digest != record[Path(filename).stem + "_sha256"]:
                raise ValueError(f"Corrupt review input {filename}")
    else:
        item["source_ids"] = [
            record["source_models"][side]["evaluation_run_id"] for side in ("run_a", "run_b")
        ]
        for uid in item["source_ids"]:
            if uid in ready:
                continue
            source = item["deferred"].get(uid)
            if not source:
                return None
            references["eval_" + uid[:8]] = _reference(*source, release, annotation)
    target = validation_target(release, record, targets, item["experiment_name"])
    if record["kind"] == "eval":
        result = _evaluation(target, run, record)
    else:
        result = _comparison(target, run, record, references)
    if result is None:
        return False
    version, changed = result
    batch = ReviewFilters(target)
    batch.include(run, record, version, changed)
    published = batch.publish()
    return target, version, changed or published


def import_results(dataset=None, release=None, *, known=None, refresh=None, validation=None):
    """Sync all verified datasets, or just one dataset for offline migration checks."""
    uri = os.environ["MLFLOW_TRACKING_URI"]
    selected = {s.strip() for s in os.getenv("REVIEW_RUNS", "").split(",") if s.strip()}
    targets = {}
    filters = {}
    if known is None:
        known = {}
    only = dataset.name if dataset is not None else None
    if release and dataset is not None:
        check_registration(dataset, release)

    def apply(run, item, ready):
        record = review_record(run / "run.json")
        mid = record["mlflow"]["run_id"]
        kind = record["kind"]
        if validation is not None:
            result = _validation_result(run, record, item, ready, targets)
            if not result:
                return result
            target, version, changed = result
            if changed or mid not in validation.registered:
                validation.dirty = True
        else:
            if (kind == "eval" and selected
                    and not selected.intersection({mid, record["id"], run.name})):
                return False
            if kind == "compare" and any(
                record["source_models"][side]["evaluation_run_id"] not in ready
                for side in ("run_a", "run_b")
            ):
                return None
            target = ReviewTarget.for_record(record, targets, only)
            if target is None:
                return False
            if "verified_records" not in target.release:
                target.release = review_release(target.release, RUN_INPUTS, target.split)
            result = (_evaluation if kind == "eval" else _comparison)(target, run, record)
            if result is None:
                logger.info("MLflow · skipped %s: %s", kind, mid)
                return False
            version, changed = result
            if target not in filters:
                filters[target] = ReviewFilters(target)
            filters[target].include(run, record, version, changed)
        linked = _link_views(target.dataset, version, item, uri)
        if changed or linked:
            logger.info("MLflow · %s %s · %d views · %s", target.dataset.name, kind,
                        len(version["views"]), mid)
            if refresh:
                refresh()
        return True

    revision = tuple(
        path.stat().st_mtime_ns if path.exists() else 0 for path in (REGISTRY, RUN_INPUTS)
    )
    if validation is not None:
        synchronize(uri, STORE, known, apply, revision=revision, history_path=validation.history,
                    on_status=review_links.sync_status, registered=validation.registered)
        return
    synchronize(uri, STORE, known, apply, revision=revision)
    for target, batch in filters.items():
        try:
            if batch.publish():
                logger.info("Updated review filters for %s/%s", target.dataset.name, target.split)
                if refresh:
                    refresh()
        except (OSError, KeyError, TypeError, ValueError, RuntimeError):
            # Retry the failed batch without polling the entire split every 15 seconds.
            for mid in batch.run_ids():
                if mid in known:
                    known[mid] = (known[mid][0], None, time.monotonic() + 60)
            logger.exception("Could not publish filters for %s", target.dataset.name)


def _refresh_catalog(catalog):
    try:
        catalog.refresh()
    except (OSError, KeyError, ValueError, TypeError, RuntimeError):
        logger.exception("FiftyOne · catalog update failed")


def watch_results(session, *, validation=False):
    """Refresh open Apps over the existing session without changing their selection."""
    try:
        period = max(1, int(os.getenv("REVIEW_SYNC_SECONDS", "15")))
    except ValueError:
        period = 15
        logger.warning("Invalid REVIEW_SYNC_SECONDS, using %ds", period)
    catalog = None
    if validation:
        from validation import ValidationCatalog

        catalog = ValidationCatalog()
    known = {}
    logger.info("MLflow · watching published evaluations and comparisons every %ds", period)
    while True:
        try:
            if catalog is not None:
                _refresh_catalog(catalog)
            import_results(known=known, refresh=session.refresh, validation=catalog)
            if catalog is not None and catalog.dirty:
                _refresh_catalog(catalog)
        except (OSError, HTTPException, ValueError, KeyError, TypeError, RuntimeError):
            logger.exception("MLflow · sync unavailable, retrying in %ds", period)
        time.sleep(period)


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
                    make_detection(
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
