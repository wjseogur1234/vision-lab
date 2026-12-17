"""Local, read-only COCO import for the AI Hub 110 review app."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import fiftyone as fo
from fiftyone import ViewField as F
from review_results import review_rows

ROOT = Path("/dataset")
NAME = "aihub-110-100k-640"
SIZES = {"train": 70000, "val": 15000, "test": 15000}


def detection(box, width, height, **attrs):
    x, y, w, h = map(float, box)
    return fo.Detection(
        label="person", bounding_box=[x / width, y / height, w / width, h / height], **attrs
    )


def rows(name):
    with (Path("/audit") / name).open() as stream:
        yield from csv.DictReader(stream)


def samples(split):
    doc = json.loads((ROOT / "annotations" / f"{split}.json").read_bytes())
    assert len(doc["images"]) == SIZES[split]
    boxes = defaultdict(list)
    for ann in doc["annotations"]:
        boxes[ann["image_id"]].append(ann)
    candidates = defaultdict(list)
    fixes = {}
    if split == "train":
        reviewed = {r["group"]: int(r["n"]) for r in rows("reviewed.csv")}
        for r in rows("groups.csv"):
            candidates[int(r["image_id"])].append((
                [float(r[k]) for k in "xywh"], int(r["votes"]), reviewed.get(r["group"])
            ))
        fixes = {int(r["image_id"]): r for r in rows("delta.csv")}

    for img in doc["images"]:
        idx = img["id"]
        width, height = img["width"], img["height"]
        path = ROOT / "images" / img["file_name"]
        if not path.is_file():
            raise FileNotFoundError(path)
        gt = [
            detection(a["bbox"], width, height, coco_id=a["id"])
            for a in boxes.pop(idx, [])
        ]
        tags = [split]
        predictions = []
        for box, votes, case in candidates.get(idx, []):
            predictions.append(detection(box, width, height, votes=votes, case_no=case))
            if case in (477, 494, 535, 550):
                tags.extend(["pending-4", f"case-{case}"])
            if votes >= 4 and "votes-4plus" not in tags:
                tags.append("votes-4plus")
        added = []
        if idx in fixes:
            fix = fixes[idx]
            tags.append("added-v1")
            added.append(detection(json.loads(fix["bbox"]), width, height, case_no=int(fix["case"])))
        yield fo.Sample(
            filepath=str(path), tags=tags, split=split, image_id=idx, video=path.parent.name,
            metadata=fo.ImageMetadata(width=width, height=height),
            ground_truth=fo.Detections(detections=gt),
            candidates=fo.Detections(detections=predictions),
            added_v1=fo.Detections(detections=added),
        )
    assert not boxes


def import_dataset():
    # Publish only a complete import. An interrupted staging dataset has no user edits.
    staging = NAME + "-importing"
    if fo.dataset_exists(staging):
        fo.delete_dataset(staging)
    ds = fo.Dataset(staging)
    for split, size in SIZES.items():
        print("Importing", split)
        ds.add_samples(samples(split), num_samples=size, progress=False)
        print(split, len(ds))
    for field, expected in (("ground_truth", 384035), ("candidates", 117827), ("added_v1", 12)):
        count = ds.count(field + ".detections")
        print(field, count)
        if count != expected:
            raise ValueError(field)
    for tag in [*SIZES, "pending-4", "added-v1", "votes-4plus"]:
        view = ds.match_tags(tag)
        if tag == "votes-4plus":
            view = view.filter_labels("candidates", F("votes") >= 4)
        ds.save_view(tag, view)
        print(tag, len(view))
    ds.name = NAME
    ds.persistent = True
    return ds


RUNS = {22: "yolo9_p2-s", 23: "dfine-s", 24: "yolo9-s", 25: "yolox-s", 26: "rfdetr-s"}
COLORS = {"tp": "#00cc66", "fp": "#ff3344", "fn": "#ffbf00"}


def import_results(ds):
    doc = json.loads((ROOT / "annotations/val.json").read_bytes())
    images = {img["id"]: img for img in doc["images"]}
    annotations = defaultdict(dict)
    for ann in doc["annotations"]:
        annotations[ann["image_id"]][ann["id"]] = ann["bbox"]
    val = ds.match(F("split") == "val")
    ids, indices, paths = val.values(["id", "image_id", "filepath"])
    sample_ids = dict(zip(indices, ids))
    if len(ids) != SIZES["val"] or sample_ids.keys() != images.keys():
        raise ValueError("Unexpected validation split")
    for idx, path in zip(indices, paths):
        if Path(path) != ROOT / "images" / images[idx]["file_name"]:
            raise ValueError(path)

    for number, model in RUNS.items():
        runs = list(Path("/eval").glob(f"run-{number:03d}__*__val__ft__110_100k"))
        if not runs:
            print("No local evaluation for", model, "leaving saved data unchanged")
            continue
        (run,) = runs
        record = json.loads((run / "run.json").read_bytes())
        metrics = json.loads((run / "metrics.json").read_bytes())
        fixed = metrics["fixed"]
        if (record["status"], record["model"], record["dataset"], record["split"],
            fixed["conf"], fixed["iou"]) != (
            "completed", model, "detect-person-110-100k-640", "val", 0.25, 0.5
        ):
            raise ValueError(run)
        fields = {k: model.replace("-", "_") + "_" + k for k in COLORS}
        versions = ds.info.get("val_results", {})
        version = [record[k] for k in ("id", "predictions_sha256", "matches_sha256")]
        if versions.get(model) == version and all(
            ds.has_sample_field(f) for f in fields.values()
        ):
            print("Reusing", model)
            continue

        print("Importing", run.name)
        values = {k: {} for k in fields}
        for idx, boxes in review_rows(run, record, images, annotations):
            img = images[idx]
            for key, items in boxes.items():
                if items:
                    values[key][sample_ids[idx]] = fo.Detections(detections=[
                        detection(box, img["width"], img["height"], result=key, **attrs)
                        for box, attrs in items
                    ])
        for key, rows_by_id in values.items():
            if sum(len(v.detections) for v in rows_by_id.values()) != fixed[key]:
                raise ValueError(f"{model}: unexpected {key} count")
        for key, field in fields.items():
            if not ds.has_sample_field(field):
                ds.add_sample_field(field, fo.EmbeddedDocumentField, embedded_doc_type=fo.Detections)
            data = {sid: values[key].get(sid) for sid in ids}
            ds.set_values(field, data, key_field="id", expand_schema=False, progress=False)
            count = val.count(field + ".detections")
            print(field, count, "boxes in", len(values[key]), "images")
            if count != fixed[key]:
                raise ValueError(field)
        name = model.replace("_", "-")
        visible = ["split", "image_id", "video"]
        ds.save_view(name, val.select_fields(visible + list(fields.values())), overwrite=True)
        for key, field in fields.items():
            view = val.exists(field).select_fields(visible + [field])
            ds.save_view(name + "-" + key, view, color=COLORS[key], overwrite=True)
        scheme = ds.app_config.color_scheme
        scheme.fields = [item for item in scheme.fields if item["path"] not in fields.values()] + [
            {"path": field, "fieldColor": COLORS[key]} for key, field in fields.items()
        ]
        ds.info["val_results"] = {**versions, model: version}
        ds.save()


if __name__ == "__main__":
    dataset = fo.load_dataset(NAME) if fo.dataset_exists(NAME) else import_dataset()
    if dataset.app_config.color_scheme is None:
        dataset.app_config.color_scheme = fo.ColorScheme(
            color_by="field",
            fields=[
                {"path": "ground_truth", "fieldColor": "#33ee55"},
                {"path": "candidates", "fieldColor": "#ffdc00"},
                {"path": "added_v1", "fieldColor": "#ff3333"},
            ],
        )
        dataset.save()
    import_results(dataset)
    print("Ready", len(dataset), dataset.list_saved_views())
    session = fo.launch_app(dataset, address="0.0.0.0", port=5151, remote=True)
    session.wait(-1)
