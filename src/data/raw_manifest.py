import csv
import json
import logging
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

from PIL import Image
from tqdm import tqdm

logger = logging.getLogger(__name__)


class Label(NamedTuple):
    path: Path
    metadata: dict


def source_files(root):
    data = root / "01.데이터"
    splits = sorted(data.glob("*.*"))
    if not splits:
        raise ValueError(f"원본 분할 폴더가 없습니다: {data}")
    for split in splits:
        if not split.is_dir():
            continue
        for folder, dirs, names in os.walk(split):
            dirs.sort()
            for name in sorted(names):
                yield split.name, Path(folder) / name


def load_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def bbox_labels(path, time_of_day):
    data = load_json(path)
    meta_by_id = {meta["id"]: meta for meta in data["meta"]}
    counts = Counter()
    for annotation in data["annotations"]:
        counts[annotation["image_id"]] += annotation["category_id"].count(7)
    location, camera = path.parent.parent.name, path.parent.name
    unknown_times = set()
    for image in data["images"]:
        image_id = image["id"]
        filename = image["file_name"].replace("\\", "/").rsplit("/", 1)[-1]
        meta = meta_by_id.get(image.get("meta_id"), {})
        raw_time = meta.get("time_space")
        mapped_time = time_of_day.get(raw_time)
        if mapped_time is None:
            if raw_time not in (None, "") and raw_time not in unknown_times:
                unknown_times.add(raw_time)
                logger.warning("알 수 없는 time_space 값(%s): %s", raw_time, path)
            mapped_time = "unknown"
        yield (location.casefold(), camera.casefold(), filename.casefold()), Label(
            path,
            {
                "label_image_id": image_id,
                "location": location,
                "camera": camera,
                "weather": str(meta.get("weather") or "").strip().lower() or "unknown",
                "time_of_day": mapped_time,
                "num_persons": counts[image_id],
            },
        )


def voc_label(path):
    annotation = ET.parse(path).getroot()
    return Label(
        path,
        {
            "action": path.parent.parent.name,
            "video_id": path.parent.name,
            "num_persons": sum(
                obj.findtext("name", "").strip().casefold() == "person"
                for obj in annotation.findall("object")
            ),
        },
    )


def index_dataset(root, dataset, image_suffixes, time_of_day):
    image_suffixes = set(image_suffixes)
    media = defaultdict(list)
    labels = defaultdict(list)
    clips = defaultdict(list)
    files = tqdm(source_files(root), desc=f"{dataset} 파일 찾기", unit="개")
    for split, path in files:
        parts = path.relative_to(root).parts
        suffix = path.suffix.lower()
        if dataset == "101":
            if parts[2] != "교통안전(Bbox)":
                continue
            if suffix == ".json":
                for key, label in bbox_labels(path, time_of_day):
                    labels[(split, "", *key)].append(label)
            elif suffix in image_suffixes:
                location, camera = path.parent.parent.name, path.parent.name
                key = (split, "", location.casefold(), camera.casefold(), path.name.casefold())
                media[key].append(path)
            continue

        folder = parts[2]
        stem = path.stem.casefold()
        if dataset == "095":
            key = (split, "", stem)
            if folder.startswith("원천데이터") and suffix == ".mp4":
                media[key].append(path)
            elif folder.startswith("라벨링데이터") and suffix == ".json":
                labels[key].append(Label(path, {"video_id": path.stem}))
        else:
            action, video = path.parent.parent.name, path.parent.name
            key = (split, folder.partition("_")[2], action.casefold(), video.casefold(), stem)
            if folder.startswith("원천데이터") and suffix in image_suffixes:
                media[key].append(path)
            elif (folder.startswith("원천데이터") and suffix == ".mp4"
                  and action.casefold() == "clip"
                  and re.fullmatch(r"fall_down_(?:[3-9]|10)", video.casefold())):
                # clip/<행동>/<영상>.mp4가 원본이다. 하위 폴더의 사본은 건너뛴다.
                clips[(*key[:2], video.casefold(), stem)].append(path)
            elif folder.startswith("라벨링데이터") and suffix == ".xml":
                labels[key].append(voc_label(path))
    if not media and not labels:
        raise ValueError(f"원본이나 라벨 파일이 없습니다: {root}")
    return media, labels, clips


def frame_number(key):
    video, stem = key[-2:]
    prefix, sep, number = stem.rpartition("_")
    if sep and prefix == video and re.fullmatch(r"[0-9]{5}", number):
        n = int(number)
        if 1 <= n <= 300:
            return n
    return None


def recover_child_media(media, labels, clips):
    # 같은 배치에서 영상과 파일명이 모두 일치할 때만 행동 폴더 차이를 허용한다.
    def by_frame_key(records):
        by_frame = defaultdict(list)
        for key in records:
            if frame_number(key) is not None:
                by_frame[key[:2] + key[-2:]].append(key)
        return by_frame

    by_image, by_label = by_frame_key(media), by_frame_key(labels)
    for identity in by_image.keys() & by_label.keys():
        if len(by_image[identity]) == len(by_label[identity]) == 1:
            old, new = by_image[identity][0], by_label[identity][0]
            if old != new and len(media[old]) == len(labels[new]) == 1:
                media[new] = media.pop(old)

    image_videos = {key[-2] for key in media}
    label_groups = defaultdict(set)
    for key in labels:
        if frame_number(key) is not None:
            label_groups[key[-2]].add(key[:-1])
    recovered, ambiguous = {}, set()
    clip_groups = defaultdict(list)
    for group in clips:
        clip_groups[group[-1]].append(group)
    for video, candidates in clip_groups.items():
        if video in image_videos or not label_groups[video]:
            continue
        if len(candidates) != 1 or len(label_groups[video]) != 1:
            ambiguous.add(video)
            continue
        clip_group, = candidates
        group, = label_groups[video]
        if group != clip_group and not (group[:2] == clip_group[:2] and group[2] == video):
            continue
        paths = clips[clip_group]
        if len(paths) != 1:
            ambiguous.add(video)
            continue
        keys = [(*group, f"{video}_{n:05}") for n in range(1, 301)]
        if all(len(labels.get(key, ())) == 1 for key in keys):
            for n, key in enumerate(keys, 1):
                recovered[key] = paths[0], n
    return recovered, ambiguous


def manifest_rows(root, dataset, image_suffixes, time_of_day):
    media, labels, clips = index_dataset(root, dataset, image_suffixes, time_of_day)
    recovered, ambiguous = recover_child_media(media, labels, clips) if dataset == "110" else ({}, set())
    keys = sorted(media.keys() | labels.keys())
    for key in tqdm(keys, desc=f"{dataset} 매칭·크기 읽기", unit="개"):
        files, annotations = media.get(key, []), labels.get(key, [])
        base = {
            "source_split": key[0],
            "batch": key[1],
            "media_type": "video" if dataset == "095" else "image",
        }
        if key in recovered:
            clip, number = recovered[key]
            row = standard_row(root, dataset, None, annotations[0])
            # 복구 대상 110 MP4의 규격은 추출 시 실제 디코더 값과 대조한다.
            yield base | row | {
                "media_type": "video_frame",
                "file_name": clip.relative_to(root).as_posix(),
                "label_image_id": number,
                "width": 3840, "height": 2160,
                "match_status": "matched",
            }
            continue
        if len(files) > 1 or len(annotations) > 1:
            pairs = [(path, None, "ambiguous") for path in files]
            pairs += [(None, label, "ambiguous") for label in annotations]
        elif files and annotations:
            pairs = [(files[0], annotations[0], "matched")]
        elif files:
            pairs = [(files[0], None, "missing_label")]
        else:
            status = "ambiguous_video" if key[-2] in ambiguous else "missing_media"
            pairs = [(None, annotations[0], status)]

        for path, label, status in pairs:
            row = standard_row(root, dataset, path, label)
            yield base | row | {"match_status": status}


def standard_row(root, dataset, path, label):
    row = {}
    if path is not None:
        row["file_name"] = path.relative_to(root).as_posix()
        if dataset == "095":
            row["video_id"] = path.stem
        else:
            with Image.open(path) as image:
                row["width"], row["height"] = image.size
            if dataset == "101":
                row.update(location=path.parent.parent.name, camera=path.parent.name)
            else:
                row.update(action=path.parent.parent.name, video_id=path.parent.name)
    if label is not None:
        row.update(label.metadata)
        row["label_file"] = label.path.relative_to(root).as_posix()
    return row


def write_manifest(root, dataset, destination, fields, image_suffixes, time_of_day):
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = Counter()
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=destination.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in manifest_rows(root, dataset, image_suffixes, time_of_day):
                writer.writerow(row)
                rows[row["match_status"]] += 1
            stream.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return rows


def find_dataset_root(raw_dir, dataset):
    roots = sorted(path for path in raw_dir.glob(f"{dataset}.*") if path.is_dir())
    if len(roots) != 1:
        raise ValueError(f"{raw_dir}에서 {dataset}.* 폴더를 하나 찾을 수 있어야 합니다.")
    return roots[0]
