"""Val-only collections and their local, rebuildable catalog projection."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory

import fiftyone as fo
from catalog import ROOT, registration
from import_validation import create_validation, validation_index
from review_results import (
    evaluation_metadata,
    matches_release,
    review_metrics,
    review_record,
    review_release,
)
from run_catalog import project_review_run
from target import ReviewTarget
from validation_rows import validation_data, validation_images

from utils.dataset_catalog import generate
from utils.file_io import sha256_file

HISTORY = Path("/outputs/fiftyone/val/history.json")


class ValidationCatalog:
    """Keep the historical selection independent from the legacy training app's state."""

    def __init__(self):
        self.history = HISTORY
        self.registered = set()
        self.dirty = True

    def refresh(self):
        if not self.dirty:
            return
        registered = set()
        entries = validation_index(fo, automatic=True, registered=registered)
        self.registered = registered
        generate(Path("/"), validation=entries)
        self.dirty = False


def validation_target(release, record, targets, experiment, annotation_sha256):
    """Reuse only the same verified release. Never fall back to a legacy registration."""
    uid = release["uid"]
    if uid in targets:
        return targets[uid]
    canonical = release["canonical_name"]
    raw = ROOT / "raw"
    image_root = validation_images(release, raw, ROOT.parent / "raw")
    matches = []
    for name in fo.list_datasets():
        data = fo.load_dataset(name)
        if data.info.get("uid") == uid and data.info.get("split") == "val":
            matches.append(data)
    if not matches:
        header, rows = validation_data(
            release, raw=raw, allow_derived=not record.get("metadata_build_hash"),
        )
        if record["kind"] == "eval" and re.fullmatch(r"eval_[a-zA-Z0-9_-]+", experiment or ""):
            header["name"] = experiment
        if header["info"]["annotation_sha256"] != annotation_sha256:
            raise ValueError(f"Different validation labels for {canonical}")
        matches.append(create_validation(header, rows, image_root=image_root))
    dataset, = matches
    dataset.reload()
    folder = raw / canonical
    info = dataset.info
    expected = {
        "canonical_name": canonical, "release_key": release["release_key"],
        "split_digest": release["split_digests"]["val"],
        "annotation_sha256": annotation_sha256,
        "manifest_sha256": release["manifest_sha256"],
    }
    if (not dataset.persistent or dataset.distinct("split") != ["val"]
            or any(info.get(k) != v for k, v in expected.items())
            or sha256_file(folder / "manifest.csv") != info["manifest_sha256"]):
        raise ValueError(f"Different validation inputs for {dataset.name}")
    for key in ("build.json", "images.csv", "objects.csv"):
        if info["metadata_sha256"] and (
            sha256_file(raw / "metadata" / canonical / key) != info["metadata_sha256"][key]
        ):
            raise ValueError(f"Changed validation metadata for {dataset.name}: {key}")
    target = ReviewTarget(release, "val", dataset=dataset, image_root=image_root)
    targets[uid] = target
    return target


def _reference(mid, item, release, annotation, store):
    """Verify a comparison source without registering that historical evaluation."""
    with TemporaryDirectory(prefix="review-ref-") as temp:
        path = project_review_run(Path(temp), store, mid, item)
        if not path:
            raise ValueError(f"Missing comparison input {mid}")
        record = review_record(path / "run.json")
        fixed = review_metrics(
            path, record, record["dataset"], annotation, release["counts"]["val"], release=release,
        )
        if fixed is None:
            raise ValueError(f"Different comparison input {mid}")
        return evaluation_metadata(path, record, fixed)


def prepare_validation(run, record, item, ready, targets, *, inputs, store):
    """Check the release and all required files before creating a validation dataset."""
    if record.get("split") != "val":
        return False
    ref = record["dataset"]
    release = review_release(registration(ref), inputs)
    if not release or not matches_release(record, ref, release):
        raise ValueError(f"Unverified validation release: {ref}")
    name = release["canonical_name"]
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError(f"Invalid validation release: {name}")
    raw = ROOT / "raw"
    digest = sha256_file(raw / name / "annotations/val.json")
    annotation = digest[:12]
    if annotation != record.get("annotation_sha256"):
        raise ValueError(f"Different validation annotations for {ref}")
    references = {}
    fixed = None
    if record["kind"] == "eval":
        fixed = review_metrics(run, record, ref, annotation, release["counts"]["val"], release=release)
        if fixed is None:
            return False
        if not record.get("per_image_sha256") or not (run / "per_image.csv").is_file():
            raise ValueError(f"No per-image metrics for {record['id']}")
        build = record.get("metadata_build_hash")
        if build:
            path = raw / "metadata" / name / "build.json"
            if sha256_file(path, 12) != build:
                raise ValueError(f"Different evaluation metadata for {ref}")
        for filename in ("predictions.json", "matches.jsonl", "per_image.csv"):
            if sha256_file(run / filename, 12) != record[Path(filename).stem + "_sha256"]:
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
            references["eval_" + uid[:8]] = _reference(*source, release, annotation, store)
    target = validation_target(release, record, targets, item["experiment_name"], digest)
    if target.annotation_hash != annotation or len(target.images) != release["counts"]["val"]:
        raise ValueError(f"Different validation inputs for {ref}")
    return target, fixed, references
