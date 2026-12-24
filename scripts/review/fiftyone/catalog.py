"""Discover project COCO exports without modifying curated review datasets."""

import csv
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import fiftyone as fo
import yaml

logger = logging.getLogger("fiftyone_review")
ROOT = Path("/data/processed")
CURATED = {
    "aihub110-person-100k-long640-filtered-s2-v1",
    "aihub110-person-100k-long640-reviewed-s2-v2",
    "detect-person-110-100k-640-2split-v2",
    "detect-person-110-100k-640-2split-v3",
}
REGISTRY = Path("/registry/datasets.yaml")


def registration(ref):
    """표준 이름과 이전 검수 이름을 동일한 등록 ID로 연결한다."""
    if not REGISTRY.is_file():
        return None
    doc = yaml.safe_load(REGISTRY.read_text())
    rows = [
        r for r in doc["releases"] if r["profile"] == "full"
        and ref in (*r["aliases"], r.get("canonical_name"), r.get("release_key"), r["uid"])
    ]
    if not rows:
        return None
    if len(rows) != 1 or rows[0]["status"] != "verified":
        raise ValueError(f"검수 데이터 연결 미확정: {ref}")
    row = rows[0]
    if ref in row.get("alias_history", {}):
        # 실제 파일은 대표 폴더에서 읽되 검수본은 원래 등록 ID로 찾는다.
        return {**row, "fiftyone": row["alias_history"][ref].get("fiftyone")}
    return {**row, **row.get("replicas", {}).get(ref, {})}


def check_registration(dataset, row):
    if not row or not row.get("fiftyone"):
        return
    saved = row["fiftyone"]
    if dataset.name != saved["name"] or str(dataset._doc.id) != saved["registration_id"]:
        raise ValueError(f"기존 검수 등록 ID 불일치: {dataset.name}")


def add_review_views(dataset):
    """Keep sample tags stable when changing the display names of saved views."""
    for tag in ("unreviewed", "corrected", "pending-4", "added-v1", "votes-4plus"):
        name = "review-" + tag
        if dataset.has_saved_view(tag) and not dataset.has_saved_view(name):
            dataset.update_saved_view_info(tag, {"name": name})
    views = {
        "review-unreviewed": dataset.match_tags("reviewed", bool=False),
        "review-reviewed": dataset.match_tags("reviewed"),
        "review-accepted": dataset.match_tags("accepted"),
        "review-needs-fix": dataset.match_tags("needs_fix"),
        "review-excluded": dataset.match_tags("excluded"),
        "review-uncertain": dataset.match_tags("uncertain"),
        "review-missing-label": dataset.match_tags("missing_bbox"),
        "review-incorrect-bbox": dataset.match_tags("incorrect_bbox"),
        "eda-background": dataset.match(fo.ViewField("num_persons") == 0),
    }
    for name, view in views.items():
        if not dataset.has_saved_view(name):
            dataset.save_view(name, view, overwrite=False)


def enrich_curated(dataset, folder):
    """Join manifest attributes by path while preserving reviewed boxes and tags."""
    height_field = "ground_truth.detections.height_px"
    if not dataset.info.get("catalog_box_height"):
        if not dataset.has_sample_field(height_field):
            dataset.add_sample_field(height_field, fo.FloatField)
        height = fo.ViewField("bounding_box")[3] * fo.ViewField("$metadata.height")
        dataset.set_field(height_field, height).save("ground_truth")
        dataset.info["catalog_box_height"] = True
        dataset.save()
    if dataset.info.get("catalog_metadata"):
        return
    with (folder / "manifest.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = {r["file_name"]: r for r in csv.DictReader(stream)}
    paths, splits = dataset.values(["filepath", "split"])
    ordered = [rows.pop(p.split("/images/", 1)[1]) for p in paths]
    if rows or splits != [r["split"] for r in ordered]:
        raise ValueError(f"Manifest mismatch for {dataset.name}")
    for field in ("source", "location", "camera", "weather", "time_of_day", "width", "height"):
        convert = int if field in ("width", "height") else str
        dataset.set_values(field, [convert(r[field]) for r in ordered])
    dataset.set_values("coco_id", dataset.values("image_id"))
    dataset.set_values("num_persons", dataset.values(fo.ViewField("ground_truth.detections").length()))
    dataset.info["catalog_metadata"] = True
    dataset.save()


def samples(folder, files):
    metadata = yaml.safe_load((folder / "metadata.yaml").read_text())
    root = folder / "images"
    if metadata.get("image_root") == "data/raw" and not root.is_dir():
        root = Path("/data/raw")
    with (folder / "manifest.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = {(r["split"], r["file_name"]): r for r in csv.DictReader(stream)}

    for path in files:
        coco = json.loads(path.read_bytes())
        labels = {c["id"]: c["name"] for c in coco["categories"]}
        boxes = defaultdict(list)
        for ann in coco["annotations"]:
            boxes[ann["image_id"]].append(ann)
        for image in coco["images"]:
            name = image["file_name"]
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(name)
            media = root / name
            if not media.is_file():
                raise FileNotFoundError(media)
            row = rows.pop((path.stem, name))
            width, height = image["width"], image["height"]
            detections = []
            for ann in boxes.pop(image["id"], []):
                x, y, w, h = ann["bbox"]
                detections.append(fo.Detection(
                    label=labels[ann["category_id"]],
                    bounding_box=[x / width, y / height, w / width, h / height],
                    height_px=float(h),
                ))
            yield fo.Sample(
                filepath=str(media), split=path.stem, coco_id=image["id"],
                source=row.get("source") or name.split(".")[0],
                location=row["location"], camera=row["camera"], weather=row["weather"],
                time_of_day=row["time_of_day"], num_persons=len(detections),
                width=width, height=height,
                ground_truth=fo.Detections(detections=detections),
            )
        if boxes:
            raise ValueError(f"Unmatched annotations in {path}")
    if rows:
        raise ValueError(f"Unmatched manifest rows in {folder}")


def register(folder, name, files, signature):
    row = registration(name)
    if row and row.get("fiftyone"):
        name = row["fiftyone"]["name"]
        if not fo.dataset_exists(name):
            raise ValueError(f"기존 검수 DB 복원 필요: {name}")
        check_registration(fo.load_dataset(name), row)
        return
    if row:
        name = row["canonical_name"]
    elif (folder / "release.yaml").is_file():
        logger.warning("등록 검증 대기: %s", name)
        return
    if name in CURATED:
        # Only the audit importer can create these versions with their review fields.
        if fo.dataset_exists(name):
            dataset = fo.load_dataset(name)
            enrich_curated(dataset, folder)
            add_review_views(dataset)
        return
    legacy = "browse-full-" + name
    if not fo.dataset_exists(name) and fo.dataset_exists(legacy):
        dataset = fo.load_dataset(legacy)
        if "catalog_inputs" in dataset.info:
            dataset.name = name
    if fo.dataset_exists(name):
        dataset = fo.load_dataset(name)
        if dataset.info.get("catalog_inputs") != signature:
            logger.warning("Keeping existing %s with different inputs. Export a new version.", name)
        if "catalog_inputs" in dataset.info:
            add_review_views(dataset)
        return
    logger.info("Catalog importing %s", name)
    # The App exposes even nonpersistent datasets during ingestion. Keep URLs stable.
    dataset = fo.Dataset(name=name)
    try:
        dataset.add_samples(samples(folder, files), progress=False)
        for path in files:
            dataset.save_view(path.stem, dataset.match(fo.ViewField("split") == path.stem))
        add_review_views(dataset)
        dataset.info = {"catalog_inputs": signature}
        dataset.save()
        dataset.persistent = True
        logger.info("Catalog ready %s (%d images)", name, len(dataset))
    finally:
        if not dataset.persistent:
            dataset.delete()


def watch_catalog(preserve_existing=False):
    """Import one export at a time, retrying incomplete inputs on the next scan."""
    seen = {}
    while True:
        for manifest in sorted((ROOT / "full").glob("*/manifest.csv")):
            folder = manifest.parent
            if folder.is_symlink():
                continue
            name = folder.name
            try:
                files = [folder / "annotations" / f"{s}.json" for s in ("train", "val", "test")]
                files = [p for p in files if p.is_file()]
                if not files:
                    continue
                inputs = [manifest, folder / "metadata.yaml", *files]
                signature = {p.name: str(p.stat().st_mtime_ns) for p in inputs}
                revision = REGISTRY.stat().st_mtime_ns if REGISTRY.is_file() else None
                marker = (signature, revision)
                if seen.get(name) != marker:
                    if preserve_existing:
                        row = registration(name)
                        if row and row.get("fiftyone"):
                            saved = row["fiftyone"]["name"]
                            dataset = fo.load_dataset(saved)
                            check_registration(dataset, row)
                            seen[name] = marker
                            continue
                        if fo.dataset_exists(name) or fo.dataset_exists("browse-full-" + name):
                            seen[name] = marker
                            continue
                    register(folder, name, files, signature)
                    seen[name] = marker
            except Exception:
                logger.exception("Catalog skipped %s", name)
        time.sleep(300)
