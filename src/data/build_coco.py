import csv
import json
import logging
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml
from tqdm import tqdm

from .child_frames import frame_path, mp4_index
from .child_zone import capture_group, sample_frames, voc_person_boxes

logger = logging.getLogger(__name__)

VERSION_SUFFIX = re.compile(r"^(?P<base>.+)-v(?P<number>\d+)$")


def free_name(name, output_dir, config_dir):
    def taken(candidate):
        return (output_dir / candidate).exists() or (config_dir / f"{candidate}.yaml").exists()

    match = VERSION_SUFFIX.match(name)
    base, number = (match["base"], int(match["number"])) if match else (name, 1)
    candidate = name
    while taken(candidate):
        number += 1
        candidate = f"{base}-v{number}"
    return candidate


def read_manifest(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_splits(split_plan):
    split_names = list(split_plan["splits"])
    split_of = {}
    for split in split_names:
        for location in split_plan["splits"][split] or []:
            if location in split_of:
                raise ValueError(f"장소가 두 분할에 있습니다: {location}")
            split_of[location] = split
    return split_names, split_of


def person_boxes(dataset_root, label_file, category_id, cache):
    if label_file not in cache:
        cache.clear()
        logger.debug("라벨 읽기: %s", label_file)
        with (dataset_root / label_file).open(encoding="utf-8-sig") as stream:
            data = json.load(stream)
        boxes = defaultdict(list)
        for annotation in data["annotations"]:
            for bbox, category in zip(annotation["bbox"], annotation["category_id"]):
                if category == category_id:
                    boxes[annotation["image_id"]].append(bbox)
        cache[label_file] = boxes
    return cache[label_file]


def clip_box(box, width, height):
    x1, y1, x2, y2 = (float(value) for value in box)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1, x2 = max(0.0, x1), min(float(width), x2)
    y1, y2 = max(0.0, y1), min(float(height), y2)
    return [x1, y1, x2 - x1, y2 - y1]


def _add_image(items, issues, row, file_name, split, raw_boxes):
    boxes = []
    width, height = int(row["width"]), int(row["height"])
    for box in raw_boxes:
        clipped = clip_box(box, width, height)
        if clipped[2] <= 0 or clipped[3] <= 0:
            issues.append((file_name, "empty_box", json.dumps(box)))
        else:
            boxes.append(clipped)
    item = {"row": row, "file_name": file_name, "split": split, "boxes": boxes}
    items[split]["person" if boxes else "background"].append(item)


def collect(manifest, dataset_root, dataset_folder, split_names, split_of, source_category):
    issues = []
    rows = sorted(read_manifest(manifest), key=lambda row: row.get("label_file") or "")
    logger.info("manifest: %s (%d행)", manifest, len(rows))
    cache = {}
    items = {split: {"person": [], "background": []} for split in split_names}
    for row in tqdm(rows, desc="라벨 매칭", unit="장"):
        file_name = f"{dataset_folder}/{row['file_name']}" if row["file_name"] else ""
        if row["match_status"] != "matched":
            issues.append((file_name or row["label_file"], row["match_status"], ""))
            continue
        split = split_of.get(row["location"])
        if split is None:
            issues.append((file_name, "unassigned_location", row["location"]))
            continue
        boxes_by_image = person_boxes(dataset_root, row["label_file"], source_category, cache)
        raw = boxes_by_image.get(int(row["label_image_id"]), [])
        _add_image(items, issues, row, file_name, split, raw)
    for split in split_names:
        logger.info(
            "%s 후보: 보행자 이미지 %d, 배경 이미지 %d",
            split, len(items[split]["person"]), len(items[split]["background"]),
        )
    for issue, count in sorted(Counter(issue[1] for issue in issues).items()):
        logger.warning("문제 항목 %s: %d건", issue, count)
    return items, issues


def collect_child_zone(manifest, raw_dir, dataset_folder, split_names, split_of, frames_per_video,
                       frames_dir=None):
    items = {split: {"person": [], "background": []} for split in split_names}
    rows = read_manifest(manifest)
    issues = [
        (f"{dataset_folder}/{row['file_name'] or row['label_file']}", row["match_status"], "")
        for row in rows if row["match_status"] != "matched"
    ]
    for row in sample_frames(rows, frames_per_video):
        if row.get("media_type") == "video_frame":
            if frames_dir is None:
                raise ValueError("분할 안에 110 추출 프레임 폴더가 없습니다.")
            path = frame_path(row)
            if not (frames_dir / path).is_file():
                raise FileNotFoundError(f"110 추출 프레임이 없습니다: {frames_dir / path}")
            file_name = (Path(frames_dir.name) / path).as_posix()
            row["source_clip"] = row["file_name"]
            row["mp4_index"] = mp4_index(int(row["label_image_id"]))
        else:
            file_name = f"{dataset_folder}/{row['file_name']}"
        group = capture_group(row["video_id"])
        if group not in split_of:
            raise ValueError(f"분할 안에 없는 촬영 묶음: {group}")
        boxes = voc_person_boxes(raw_dir / dataset_folder / row["label_file"])
        _add_image(items, issues, row, file_name, split_of[group], boxes)
    return items, issues


def background_target(person_count, background_ratio):
    return round(person_count * background_ratio / (1 - background_ratio))


def select(items, split_names, background_ratio, fraction, seed):
    rng = random.Random(seed)
    selected = {}
    for split in split_names:
        persons = sorted(items[split]["person"], key=lambda item: item["file_name"])
        backgrounds = sorted(items[split]["background"], key=lambda item: item["file_name"])
        if fraction < 1:
            persons = rng.sample(persons, round(len(persons) * fraction))
        wanted = background_target(len(persons), background_ratio)
        backgrounds = rng.sample(backgrounds, min(wanted, len(backgrounds)))
        if len(backgrounds) < wanted:
            logger.warning("%s 배경 이미지 부족: %d/%d", split, len(backgrounds), wanted)
        selected[split] = sorted(persons + backgrounds, key=lambda item: item["file_name"])
        logger.info("%s 선택: 보행자 %d, 배경 %d", split, len(persons), len(backgrounds))
    return selected


def select_sources(candidates, split_names, background_ratio, fraction, seed):
    selected = {split: [] for split in split_names}
    summaries = {}
    for source, items in candidates.items():
        logger.info("%s 출처별 이미지 선택", source)
        summaries[source] = {}
        for split, images in select(items, split_names, background_ratio, fraction, seed).items():
            for item in images:
                item["row"]["source"] = source
            selected[split].extend(images)
            backgrounds = sum(not item["boxes"] for item in images)
            persons = len(images) - backgrounds
            wanted = background_target(persons, background_ratio)
            summaries[source][split] = {
                "person_candidates": len(items[split]["person"]),
                "background_candidates": len(items[split]["background"]),
                "images": len(images), "person_images": persons, "background_images": backgrounds,
                "background_target": wanted, "background_shortfall": wanted - backgrounds,
                "boxes": sum(len(item["boxes"]) for item in images),
            }
    return selected, summaries


def prepare(
    split_plan,
    split_names,
    split_of,
    manifest,
    raw_dir,
    dataset_folder,
    source_category,
    background_ratio,
    fraction,
    seed,
    *,
    frames_root=None,
):
    manifest = Path(manifest)
    raw_dir = Path(raw_dir)
    child = split_plan.get("child_zone")
    if child and Path(split_plan["source_manifest"]) != manifest:
        raise ValueError("101 manifest가 통합 분할 안과 다릅니다.")
    items, issues = collect(
        manifest, raw_dir / dataset_folder, dataset_folder,
        split_names, split_of, source_category,
    )
    if not child:
        selected = select(items, split_names, background_ratio, fraction, seed)
        return selected, issues, {
            "dataset_folder": dataset_folder,
            "source_manifest": str(manifest),
            "source_category": source_category,
        }

    child_splits, capture_split = load_splits(child)
    if set(child_splits) != set(split_names):
        raise ValueError("101과 110의 분할 이름이 다릅니다.")
    frames_folder = child.get("frames_folder")
    if frames_folder and frames_root is None:
        raise ValueError("110 추출 프레임 기준 폴더(frames_root)를 지정하세요.")
    frames_dir = Path(frames_root) / frames_folder if frames_folder else None
    child_items, child_issues = collect_child_zone(
        Path(child["source_manifest"]), raw_dir, child["dataset_folder"],
        split_names, capture_split, child["frames_per_video"], frames_dir,
    )
    selected, summary = select_sources(
        {"101": items, "110": child_items}, split_names, background_ratio,
        fraction, seed,
    )
    source_issues = {"101": issues, "110": child_issues}
    provenance = {
        "dataset_folder": [dataset_folder, child["dataset_folder"]],
        "source_manifest": {"101": str(manifest), "110": child["source_manifest"]},
        "source_category": {"101": source_category, "110": "person"},
        "frames_per_video": child["frames_per_video"],
        "source_summary": summary,
        "source_issues": {
            source: dict(Counter(row[1] for row in rows))
            for source, rows in source_issues.items()
        },
    }
    if any(item["row"].get("media_type") == "video_frame"
           for split in child_items.values() for bucket in split.values() for item in bucket):
        provenance["frames_folder"] = frames_folder
    issues = [(*row, source) for source, rows in source_issues.items() for row in rows]
    return selected, issues, provenance


def dataset_layout(split_plan, provenance, raw_dir, frames_root, destination,
                   manifest_fields, issue_fields):
    """출처 구성에 맞춰 CSV 열, 링크할 이미지 폴더, 이미지 루트를 정한다.

    110 추출 프레임을 쓰면 원본 폴더와 프레임 폴더를 `images/` 아래에 링크한다.
    그때 이미지 루트는 `destination/images`다. 아니면 `raw_dir`이다.
    """
    combined = "child_zone" in split_plan
    manifest_fields = [*manifest_fields, *(["source", "video_id"] if combined else [])]
    issue_fields = [*issue_fields, *(["source"] if combined else [])]
    image_sources = []
    image_root = Path(raw_dir)
    if "frames_folder" in provenance:
        image_sources = [Path(raw_dir) / name for name in provenance["dataset_folder"]]
        image_sources.append(Path(frames_root) / provenance["frames_folder"])
        image_root = Path(destination) / "images"
        manifest_fields.extend(["media_type", "source_clip", "mp4_index"])
    return manifest_fields, issue_fields, image_sources, image_root


def coco_document(items, class_name):
    images, annotations = [], []
    for image_id, item in enumerate(items, start=1):
        row = item["row"]
        images.append({
            "id": image_id,
            "file_name": item["file_name"],
            "width": int(row["width"]),
            "height": int(row["height"]),
        })
        for box in item["boxes"]:
            annotations.append({
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [round(value, 2) for value in box],
                "area": round(box[2] * box[3], 2),
                "iscrowd": 0,
            })
    return {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": class_name}],
    }


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_test_subsets(directory, document, items, sources):
    for source in sources:
        images = [image for image, item in zip(document["images"], items)
                  if item["row"]["source"] == source]
        image_ids = {image["id"] for image in images}
        annotations = [a for a in document["annotations"] if a["image_id"] in image_ids]
        subset = dict(document, images=images, annotations=annotations)
        with (directory / f"test-{source}.json").open("w", encoding="utf-8") as stream:
            json.dump(subset, stream, ensure_ascii=False)


def write_dataset(
    destination, selected, issues, split_names, class_name,
    manifest_fields, issue_fields, provenance, overwrite=False, image_sources=(),
):
    if destination.exists() and not overwrite:
        raise FileExistsError(f"이미 있습니다: {destination}. 버전을 올리거나 overwrite=true를 쓴다.")
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    (temporary / "annotations").mkdir(parents=True)
    if image_sources:
        # 루트 아래에는 링크만 둔다. COCO의 원본 상대 경로를 그대로 읽는다.
        images = temporary / "images"
        images.mkdir()
        for source in image_sources:
            if not source.is_dir():
                raise FileNotFoundError(f"이미지 원본 폴더가 없습니다: {source}")
            (images / source.name).symlink_to(os.path.relpath(source, images), target_is_directory=True)

    summary = {}
    manifest_rows = []
    for split in tqdm(split_names, desc="COCO 쓰기", unit="분할"):
        document = coco_document(selected[split], class_name)
        with (temporary / "annotations" / f"{split}.json").open("w", encoding="utf-8") as stream:
            json.dump(document, stream, ensure_ascii=False)
        if split == "test" and "source_summary" in provenance:
            write_test_subsets(temporary / "annotations", document, selected[split],
                               provenance["source_summary"])
        summary[split] = {
            "images": len(document["images"]),
            "background_images": sum(not item["boxes"] for item in selected[split]),
            "boxes": len(document["annotations"]),
        }
        for item in selected[split]:
            manifest_rows.append(
                item["row"] | {
                    "file_name": item["file_name"],
                    "split": split,
                    "num_persons": len(item["boxes"]),
                }
            )
    write_csv(temporary / "manifest.csv", manifest_fields, manifest_rows)
    issue_rows = [dict(zip(issue_fields, issue)) for issue in issues]
    write_csv(temporary / "issues.csv", issue_fields, issue_rows)

    metadata = {
        "name": destination.name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **provenance,
        "summary": summary,
        "issues": dict(Counter(issue[1] for issue in issues)),
    }
    with (temporary / "metadata.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(metadata, stream, allow_unicode=True, sort_keys=False)

    if destination.exists():
        shutil.rmtree(destination)
    temporary.rename(destination)
    logger.info("데이터셋 저장: %s", destination)
    return metadata


def write_config(path, dataset_dir, image_root, split_names, class_name,
                 generator="scripts/data/build_coco.py"):
    image_root = image_root.absolute().as_posix()
    config = {"path": dataset_dir.absolute().as_posix()}
    config |= {split: image_root for split in split_names}
    config["annotations"] = {split: f"annotations/{split}.json" for split in split_names}
    config["names"] = {0: class_name}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"# {generator}가 만든다. 손으로 고치지 않는다.\n")
        yaml.safe_dump(config, stream, allow_unicode=True, sort_keys=False)
    logger.info("LibreYOLO YAML 저장: %s", path)
