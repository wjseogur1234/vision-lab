"""Publish local filter projections without re-evaluating or replacing saved views."""

import json
from datetime import datetime, timezone

import fiftyone as fo
from bson import ObjectId
from features import (
    ENVIRONMENT,
    IMAGE_FIELDS,
    count_fields,
    patch_sample,
    read_counts,
    read_metadata,
)
from fiftyone.core import odm
from fiftyone.core.odm import SidebarGroupDocument
from pymongo import UpdateOne

from tracking.run_identity import review_prefix

GROUPS = {
    "Ground Truth": ("ground_truth", "candidates", "added_v1"),
    "Dataset": ("split", "image_id", "coco_id", "file_name"),
    "Source": ("source", "source_media_type", "video", "video_id", "capture_group"),
    "Environment": ENVIRONMENT,
    "Scene": ("person_count", "num_persons", "density", "presence"),
    "Image": ("width", "height", "resolution"),
}
BOX = {"size_bucket": fo.StringField, "area_px": fo.FloatField, "touches_border": fo.BooleanField,
       "coco_id": fo.IntField}
SCHEMA = 1


def _schema(dataset, tables, enriched):
    fields = {k: fo.StringField for k in (IMAGE_FIELDS if enriched else ("density", "presence"))}
    labels = {"ground_truth": dict(BOX, height_px=fo.FloatField)}
    for version, _ in tables:
        fields.update(dict.fromkeys(count_fields(version), fo.IntField))
        labels[version["prediction_field"]] = dict(
            BOX, result=fo.StringField, iou=fo.FloatField, prediction_index=fo.IntField,
        )
        labels[version["missed_field"]] = dict(BOX, result=fo.StringField, best_iou=fo.FloatField)
    for name, attrs in labels.items():
        fields.update({f"{name}.detections.{k}": t for k, t in attrs.items()})
    existing = dataset.get_field_schema(flat=True)
    for name, field in fields.items():
        if name in existing and not isinstance(existing[name], field):
            raise ValueError(f"Incompatible review field: {name}")
    missing = {k: t() for k, t in fields.items() if k not in existing}
    if missing:
        dataset.add_dynamic_sample_fields(missing)


def _write(target, tables, metadata, include_gt):
    # Use atomic leaf updates, never save whole arrays from a stale SDK sample.
    collection = odm.get_db_conn()[target.dataset._sample_collection_name]
    ids = {ObjectId(sid): idx for idx, sid in target.sample_ids.items()}
    projection = {"last_modified_at": 1}
    if include_gt:
        projection.update(dict.fromkeys(IMAGE_FIELDS, 1))
        projection["ground_truth"] = 1
    for version, _ in tables:
        projection[version["prediction_field"]] = 1
        projection[version["missed_field"]] = 1
    writes = []

    def flush():
        if writes and collection.bulk_write(writes).matched_count != len(writes):
            raise ValueError("Concurrent sample edit during review sync")
        writes.clear()

    with collection.find({"split": target.split}, projection).batch_size(128) as cursor:
        for sample in cursor:
            idx = ids.pop(sample["_id"])
            changes = patch_sample(sample, target, idx, tables, metadata, include_gt)
            if not changes:
                continue
            query = {"_id": sample["_id"], "last_modified_at": sample["last_modified_at"]}
            changes["last_modified_at"] = datetime.now(timezone.utc)
            writes.append(UpdateOne(query, {"$set": changes}))
            if len(writes) >= 128:
                flush()
    if ids:
        raise ValueError(f"Missing review samples: {len(ids)}")
    flush()


def _fields(version):
    return [version["prediction_field"], version["missed_field"], *count_fields(version)]


def _layout(dataset, versions):
    existing = dataset.app_config.sidebar_groups or []
    schema = dataset.get_field_schema()
    groups = {"Ground Truth": [f for f in GROUPS["Ground Truth"] if f in schema]}
    for version in sorted(versions, key=lambda v: (v["model"], v["run_id"])):
        names = _fields(version)
        prefix = review_prefix(version["model"]).replace("_", "-").upper()
        prefix = prefix.replace("RFDETR-", "RF-DETR-").replace("DFINE-", "D-FINE-")
        if prefix in groups or prefix in GROUPS:
            prefix += " · " + version["run_id"][:8]
        groups[prefix] = names
        for name in names:
            field = schema[name]
            info = dict(field.info or {})
            info["vision_lab"] = {
                "model_id": version["model"], "run_id": version["run_id"],
                "mlflow_run_id": version["mlflow_run_id"],
            }
            if field.info != info:
                field.info = info
                if not field.description:
                    field.description = f"{version['model']} · {version['run_id']} · {name}"
                field.save()

    for name, fields in GROUPS.items():
        groups[name] = [f for f in fields if f in schema]

    # Keep unrelated custom paths and the user's expansion state.
    managed = {f for paths in groups.values() for f in paths}
    expanded = {g.name: g.expanded for g in existing}
    others = []
    for group in existing:
        extra = [p for p in group.paths if p not in managed]
        if group.name in groups:
            groups[group.name].extend(extra)
        elif extra or not group.paths:
            group.paths = extra
            others.append(group)
    # Keep the model labels above the fold on a first import.
    defaults = [
        SidebarGroupDocument(name=name, paths=[], expanded=False)
        for name in ("tags", "metadata") if name not in expanded
    ]
    dataset.app_config.sidebar_groups = defaults + [
        SidebarGroupDocument(name=name, paths=paths, expanded=expanded.get(name, True))
        for name, paths in groups.items() if paths
    ] + others
    dataset.save()


def _extend_views(dataset, version, extra):
    # SDK save_view(overwrite=True) replaces the view ID. Only widen the generated
    # SelectFields stage in place; preserve ordering, filters, slug, notes and color.
    for name in version["views"].values():
        doc = dataset._get_saved_view_doc(name)
        if "Run ID " + version["run_id"] not in (doc.description or "").splitlines():
            continue
        for pos, raw in enumerate(doc.view_stages):
            stage = json.loads(raw)
            if stage["_cls"] != "fiftyone.core.stages.SelectFields":
                continue
            fields = dict(stage["kwargs"]).get("field_names")
            if not fields or "ground_truth" not in fields:
                continue
            added = [k for k in extra if k not in fields]
            if added:
                fields.extend(added)
                doc.view_stages[pos] = json.dumps(stage)
                doc.save()
            break


class ReviewFilters:
    """Collect verified CSVs before temporary run links expire. Write each sample once."""

    def __init__(self, target):
        self.target = target
        self.tables = []
        self.views = []
        self.state = {}
        self.previous = target.dataset.info.get("review_filters", {})
        self.build = self.previous.get(target.split)
        if self.build == "coco":
            self.build = None
        self.metadata = None

    def include(self, run, record, version, changed):
        uid = version["run_id"]
        if record["kind"] == "eval":
            if not record.get("per_image_sha256"):
                # Legacy evaluations can still link their original saved views.
                return
            build = record.get("metadata_build_hash")
            if build and self.build and self.build != build:
                raise ValueError("Conflicting metadata builds for the same evaluation split")
            signature = [SCHEMA, record["per_image_sha256"], build]
            if self.previous.get(uid) != signature or changed:
                counts = read_counts(run, self.target, record, read_fixed(run))
                if build and self.metadata is None:
                    self.metadata = read_metadata(self.target, build)
                    self.build = build
                self.tables.append((version, counts))
                self.state[uid] = signature
        else:
            # A comparison can precede either opt-in. Widen its views in place later.
            enabled = {v["run_id"] for v in self.target.dataset.info.get("evaluations", {}).values()
                       if v["run_id"] in self.previous or v["run_id"] in self.state}
            signature = [SCHEMA, *sorted(s["evaluation_run_id"] for s in version["sources"].values()
                                         if s["evaluation_run_id"] in enabled)]
            if changed or self.previous.get(uid) != signature:
                self.views.append(version)
                self.state[uid] = signature

    def run_ids(self):
        for version, _ in self.tables:
            yield version["mlflow_run_id"]
        for version in self.views:
            yield version["mlflow_run_id"]

    def publish(self):
        if not self.tables and not self.views:
            return False
        target = self.target
        dataset = target.dataset
        if self.tables:
            include_gt = self.previous.get(target.split) != (self.build or "coco")
            _schema(dataset, self.tables, bool(self.build))
            _write(target, self.tables, self.metadata or ({}, {}), include_gt)
            self.state[target.split] = self.build or "coco"
        versions = {v["run_id"]: v for v in dataset.info.get("evaluations", {}).values()
                    if all(dataset.has_sample_field(f) for f in _fields(v))}
        _layout(dataset, versions.values())
        visible = [f for paths in GROUPS.values() for f in paths
                   if f not in ("candidates", "added_v1") and dataset.has_sample_field(f)]
        for version, _ in self.tables:
            _extend_views(dataset, version, visible + count_fields(version))
        for version in self.views:
            extra = list(visible)
            for source in version["sources"].values():
                evaluation = versions.get(source["evaluation_run_id"])
                if evaluation:
                    extra.extend(_fields(evaluation))
            _extend_views(dataset, version, extra)
        dataset.info["review_filters"] = {**dataset.info.get("review_filters", {}), **self.state}
        dataset.save()
        return True


def read_fixed(run):
    return json.loads((run / "metrics.json").read_bytes())["fixed"]
