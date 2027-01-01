"""Resolve an evaluation against the exact registered FiftyOne dataset and split."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import fiftyone as fo
from catalog import ROOT, check_registration, registration


class ReviewTarget:
    """Cache one split's COCO data and sample IDs for a single synchronization pass."""

    def __init__(self, release, split, *, dataset=None, image_root=None):
        self.release = release
        self.split = split
        name = release["canonical_name"]
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError(f"Invalid dataset name: {name}")
        folder = ROOT / "raw" / name
        self.folder = folder
        image_root = image_root or folder / "images"
        saved = release.get("fiftyone") or {}
        if dataset is None:
            dataset = fo.load_dataset(saved.get("name") or name)
            check_registration(dataset, release)
            if not dataset.persistent or not (saved or "catalog_inputs" in dataset.info):
                raise ValueError(f"Waiting for catalog registration: {name}")
        dataset.reload()
        self.dataset = dataset
        if not dataset.has_sample_field("ground_truth"):
            raise ValueError(f"Missing ground truth: {dataset.name}")
        raw = (folder / "annotations" / f"{split}.json").read_bytes()
        self.annotation_hash = hashlib.sha256(raw).hexdigest()[:12]
        coco = json.loads(raw)
        self.images = {image["id"]: image for image in coco["images"]}
        if not self.images or len(self.images) != len(coco["images"]):
            raise ValueError(f"Missing or duplicate image IDs: {name}/{split}")
        if len(self.images) != release["counts"][split]:
            raise ValueError(f"Unexpected image count: {name}/{split}")
        self.annotations = defaultdict(dict)
        for ann in coco["annotations"]:
            idx = ann["image_id"]
            if idx not in self.images or ann["id"] in self.annotations[idx]:
                raise ValueError(f"Unknown image or duplicate annotation: {idx}")
            self.annotations[idx][ann["id"]] = ann["bbox"]
        self.view = dataset.match(fo.ViewField("split") == split)
        id_field = "image_id" if dataset.has_sample_field("image_id") else "coco_id"
        self.visible = ["split", id_field, "ground_truth"]
        self.visible.extend(f for f in ("video", "source") if dataset.has_sample_field(f))
        ids, image_ids, paths = self.view.values(["id", id_field, "filepath"])
        self.sample_ids = dict(zip(image_ids, ids))
        if len(ids) != len(self.images) or self.sample_ids.keys() != self.images.keys():
            raise ValueError(f"Unexpected {split} split for {name}")
        for idx, path in zip(image_ids, paths):
            file = Path(self.images[idx]["file_name"])
            if file.is_absolute() or ".." in file.parts or Path(path) != image_root / file:
                raise ValueError(f"Unexpected {split} filepath for {name}: {path}")

    @classmethod
    def for_record(cls, record, targets, only=None):
        """Resolve names through the registry, never by matching label hashes alone."""
        ref, split = record["dataset"], record["split"]
        key = (ref, split)
        if key not in targets:
            release = registration(ref)
            if not release or split not in release["split_digests"]:
                raise ValueError(f"Unverified dataset or split: {ref}/{split}")
            saved = release.get("fiftyone") or {}
            if only and (saved.get("name") or release["canonical_name"]) != only:
                return None
            # Several historical aliases can point to one registered collection.
            canonical = (saved.get("name") or release["canonical_name"], split)
            if canonical not in targets:
                targets[canonical] = cls(release, split)
            targets[key] = targets[canonical]
        return targets[key]
