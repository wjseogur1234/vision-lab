"""AI Hub 110의 촬영 묶음, 프레임 샘플링, VOC 라벨을 읽는다."""

import re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

CAPTURE_GROUP = re.compile(r"^(\d{4}_\d{2}_\d{2}_\d{2}_\d{2})_")


def capture_group(video_id, strict=True):
    """영상 이름 앞의 촬영 시각 `YYYY_MM_DD_HH_MM`을 돌려준다.

    형식이 다르면 `strict`일 때 멈추고, 아니면 영상 이름을 그대로 돌려준다.
    """
    match = CAPTURE_GROUP.match(video_id)
    if match:
        return match[1]
    if strict:
        raise ValueError(f"촬영 시각을 읽을 수 없습니다: {video_id}")
    return video_id


def sample_frames(rows, frames_per_video):
    if frames_per_video < 1:
        raise ValueError("영상별 프레임 수는 1 이상이어야 합니다.")
    videos = defaultdict(dict)
    for row in rows:
        if row["match_status"] != "matched":
            continue
        video = row["video_id"].casefold()
        if row.get("media_type") == "video_frame":
            frame = int(row["label_image_id"])
        else:
            frame = int(Path(row["file_name"]).stem.rsplit("_", 1)[-1])
        if frame in videos[video]:
            raise ValueError(f"중복 프레임: {video}, {frame}")
        videos[video][frame] = row

    for video in sorted(videos):
        frames = videos[video]
        numbers = sorted(frames)
        count = min(len(numbers), frames_per_video)
        for i in range(count):
            yield frames[numbers[i * len(numbers) // count]]


def voc_person_objects(label_path):
    for obj in ElementTree.parse(label_path).getroot().findall("object"):
        if obj.findtext("name", "").strip().casefold() == "person":
            yield obj


def voc_person_boxes(label_path):
    keys = ("xmin", "ymin", "xmax", "ymax")
    return [
        [float(obj.findtext(f"bndbox/{key}", "")) for key in keys]
        for obj in voc_person_objects(label_path)
    ]
