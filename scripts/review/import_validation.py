r"""One-time import of validation_rows.py output into the running manual FiftyOne App.

From the repository root, with the manual Compose overlay active:

    set -o pipefail
    docker compose run --rm --no-deps -T lab python scripts/review/validation_rows.py | \
        docker compose exec -T fiftyone python -c "$(cat scripts/review/import_validation.py)" | \
        docker compose run --rm --no-deps -T lab python -m data.catalog --fiftyone-val

To refresh the catalog without importing, run the last two commands with --catalog
immediately after the quoted python -c argument.

No catalog watcher, review plugin or evaluation worker is involved.
"""

import json
import os
import sys
from pathlib import Path

MEDIA = Path("/data/processed/raw")
DATASETS = ("eval_mix-f1", "eval_110-f1")


def _samples(folder, rows):
    import fiftyone as fo

    for fields, boxes in rows:
        rel = Path(fields["file_name"])
        if rel.is_absolute() or ".." in rel.parts or fields["split"] != "val":
            raise ValueError(f"Invalid validation image: {rel}")
        path = str(folder / rel)
        meta = fo.ImageMetadata.build_for(path)
        width, height = fields.pop("width"), fields.pop("height")
        if (width, height) != (meta.width, meta.height):
            raise ValueError(f"Unexpected image dimensions: {path}")
        detections = []
        for attrs in boxes:
            x, y, w, h = map(float, attrs.pop("bbox"))
            detections.append(fo.Detection(
                label="person", bounding_box=[x / width, y / height, w / width, h / height],
                x=x, y=y, w=w, h=h, **attrs,
            ))
        yield fo.Sample(
            filepath=path, metadata=meta, ground_truth=fo.Detections(detections=detections),
            **fields,
        )


def _description(name, canonical):
    return (f"MLflow 실험명 {name} · val · 이미지, 정답, 메타데이터\n"
            f"data/processed/raw/{canonical}/annotations/val.json")


def _layout(dataset):
    from fiftyone.core.odm import SidebarGroupDocument

    groups = [
        ("tags", [], False),
        ("metadata", [], False),
        ("labels", ["ground_truth"], True),
        ("Scene", ["person_count", "presence", "density"], True),
        ("Source", ["source", "source_media_type", "video_id", "capture_group"], True),
        ("Environment", [
            "location", "camera", "camera_kind", "weather", "time_of_day",
            "crosswalk", "road_type", "light", "blocked", "resolution",
        ], dataset.name == "eval_mix-f1"),
        ("Dataset", ["split", "image_id", "file_name"], False),
        ("primitives", [], False),
    ]
    dataset.app_config.sidebar_groups = [
        SidebarGroupDocument(name=name, paths=paths, expanded=expanded)
        for name, paths, expanded in groups
    ]


def _check(dataset, counts):
    if (len(dataset) != counts["images"] or dataset.distinct("split") != ["val"]
            or dataset.count("ground_truth.detections") != counts["objects"]
            or dataset.count_values("density") != counts["density"]
            or dataset.count_values("source") != counts["source"]
            or dataset.count_values("ground_truth.detections.size_bucket") != counts["size_bucket"]):
        raise ValueError(f"Validation counts differ for {dataset.name}")


def validation_index(fo, *, automatic=False):
    """Only report persistent validation datasets with registered inputs."""
    entries = {}
    for name in fo.list_datasets() if automatic else DATASETS:
        if not fo.dataset_exists(name):
            continue
        dataset = fo.load_dataset(name)
        info = dataset.info
        if not dataset.persistent or info.get("split") != "val" or not info.get("uid"):
            continue
        if dataset.distinct("split") != ["val"] or info["uid"] in entries:
            raise ValueError(f"Unexpected validation dataset: {name}")
        entries[info["uid"]] = {
            "name": name, "split_digest": info["split_digest"],
            "images": len(dataset), "objects": dataset.count("ground_truth.detections"),
        }
        if automatic:
            entries[info["uid"]]["views"] = {
                version["run_id"]: next(iter(version["views"].values()))
                for group in ("evaluations", "comparisons")
                for version in info.get(group, {}).values() if version.get("views")
                and version["run_id"] in info.get("review_filters", {})
            }
    return entries


def create_validation(header, rows, *, image_root=None):
    """Publish a new validation split only after image, label and field counts agree."""
    import fiftyone as fo

    name, info, counts = header["name"], header["info"], header["counts"]
    canonical = info["canonical_name"]
    folder = image_root or MEDIA / canonical / "images"
    if fo.dataset_exists(name) or info["split"] != "val":
        raise ValueError(f"Refusing to replace {name}")
    dataset = fo.Dataset()
    try:
        print(f"Importing {name} / val", file=sys.stderr, flush=True)
        dataset.info = info
        dataset.description = _description(name, canonical)
        dataset.default_classes = ["person"]
        dataset.add_samples(
            _samples(folder, rows), num_samples=counts["images"],
            dynamic=True, progress=False,
        )
        _check(dataset, counts)
        dataset.name = name
        _layout(dataset)
        dataset.save()
        dataset.persistent = True
        print(f"Saved {name}: {len(dataset)} images, {counts['objects']} boxes",
              file=sys.stderr, flush=True)
        return dataset
    finally:
        if not dataset.persistent:
            dataset.delete()


def main():
    if Path("/review").exists() or not MEDIA.is_dir():
        raise RuntimeError("Use the manual FiftyOne service with validation images mounted")
    # Connect only to the embedded database already running in this container.
    log = Path("/state/.fiftyone/var/lib/mongo/log/mongo.log")
    port = next(json.loads(line)["attr"]["port"] for line in reversed(log.read_text().splitlines())
                if "Waiting for connections" in line)
    os.environ["FIFTYONE_DATABASE_URI"] = f"mongodb://127.0.0.1:{port}"
    os.environ["FIFTYONE_SERVER"] = "1"
    import fiftyone as fo

    if sys.argv[1:] == ["--catalog"]:
        print(json.dumps(validation_index(fo)))
        return
    if sys.argv[1:]:
        raise ValueError("Only --catalog is supported")

    for name in DATASETS:
        header = json.loads(sys.stdin.readline())
        info, counts = header["info"], header["counts"]
        canonical = info["canonical_name"]
        folder = MEDIA / canonical / "images"
        if (header["name"] != name or info["split"] != "val" or Path(canonical).name != canonical
                or not folder.is_dir() or not folder.is_mount()):
            raise ValueError(f"Check validation image mount for {name}")
        if fo.dataset_exists(name):
            dataset = fo.load_dataset(name)
            if dataset.info != info:
                raise ValueError(f"Keeping existing dataset with different inputs: {name}")
            _check(dataset, counts)
            for _ in range(counts["images"]):
                if not sys.stdin.readline():
                    raise ValueError("Incomplete sample stream")
            print(f"Kept existing {name}", file=sys.stderr, flush=True)
            continue

        if fo.dataset_exists(name.removeprefix("eval_")):
            raise ValueError(f"Rename the existing validation dataset before importing {name}")
        rows = (json.loads(sys.stdin.readline()) for _ in range(counts["images"]))
        create_validation(header, rows)
    print(json.dumps(validation_index(fo)))


if __name__ == "__main__":
    main()
