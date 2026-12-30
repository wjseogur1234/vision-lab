"""AI Hub 110의 검증된 10 Hz XML 번호를 15 fps MP4에 대응시킨다."""

import csv
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from tqdm import tqdm

from .catalog import refresh_for
from .child_zone import sample_frames


def mp4_index(number):
    if not 1 <= number <= 300:
        raise ValueError(f"110 XML 프레임 번호 범위 초과: {number}")
    return (number - 1) * 3 // 2


def frame_path(row):
    return Path(row["action"]) / row["video_id"] / Path(row["label_file"]).with_suffix(".jpg").name


def extract_clip(source, rows, destination):
    import cv2

    targets = {mp4_index(int(row["label_image_id"])): frame_path(row) for row in rows}
    cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        props = (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT,
                 cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT)
        if tuple(cap.get(prop) for prop in props) != (3840, 2160, 15, 450):
            raise ValueError(f"검증된 110 영상 규격과 다릅니다: {source}")
        for index in range(max(targets) + 1):
            if not cap.grab():
                raise OSError(f"프레임 읽기 실패: {source}, {index}")
            if index in targets:
                path = destination / targets[index]
                path.parent.mkdir(parents=True, exist_ok=True)
                ok, image = cap.retrieve()
                if not ok or not cv2.imwrite(str(path), image):
                    raise OSError(f"프레임 저장 실패: {source}, {index}")
    finally:
        cap.release()


def extract_frames(manifest, source_root, destination, frames_per_video):
    if destination.exists():
        raise FileExistsError(f"추출 폴더가 이미 있습니다: {destination}")
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["media_type"] == "video_frame"]
    selected = sorted(sample_frames(rows, frames_per_video), key=lambda r: r["file_name"])
    if not selected:
        raise ValueError("110 manifest에 복구할 MP4 프레임이 없습니다.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "frames"
        for clip, frames in tqdm(groupby(selected, key=lambda r: r["file_name"]), unit="영상"):
            extract_clip(source_root / clip, frames, staging)
        staging.rename(destination)
    refresh_for(destination)
    return len(selected)
