"""Val-only collections and their local, rebuildable catalog projection."""

import re
from pathlib import Path

import fiftyone as fo
from catalog import ROOT
from import_validation import create_validation, validation_index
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
        entries = validation_index(fo, automatic=True)
        self.registered = {
            v["mlflow_run_id"]
            for item in entries.values()
            for group in ("evaluations", "comparisons")
            for v in fo.load_dataset(item["name"]).info.get(group, {}).values()
            if v["run_id"] in item["views"] and v.get("mlflow_run_id")
        }
        generate(Path("/"), validation=entries)
        self.dirty = False


def validation_target(release, record, targets, experiment):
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
        if header["info"]["annotation_sha256"][:12] != record["annotation_sha256"]:
            raise ValueError(f"Different validation labels for {canonical}")
        matches.append(create_validation(header, rows, image_root=image_root))
    dataset, = matches
    dataset.reload()
    folder = raw / canonical
    info = dataset.info
    expected = {
        "canonical_name": canonical, "release_key": release["release_key"],
        "split_digest": release["split_digests"]["val"],
        "annotation_sha256": sha256_file(folder / "annotations/val.json"),
        "manifest_sha256": release["manifest_sha256"],
    }
    if (not dataset.persistent or dataset.distinct("split") != ["val"]
            or any(info.get(k) != v for k, v in expected.items())
            or info["annotation_sha256"][:12] != record["annotation_sha256"]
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
