import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from data.build_coco import collect_child_zone, write_dataset
from data.child_frames import extract_frames, frame_path, mp4_index
from data.child_zone import sample_frames


def video_row(n):
    video = "2020_11_05_13_02_walk_A"
    return {
        "media_type": "video_frame", "match_status": "matched", "action": "fall_down_3",
        "video_id": video, "file_name": f"clip/{video}.mp4", "label_image_id": n,
        "label_file": f"labels/{video}_{n:05}.xml", "width": 3840, "height": 2160,
    }


def test_samples_xml_sequence_before_mapping_to_mp4():
    rows = list(sample_frames((video_row(n) for n in range(300, 0, -1)), 38))
    assert [r["label_image_id"] for r in rows] == [1 + i * 300 // 38 for i in range(38)]
    assert [mp4_index(n) for n in (1, 2, 3, 282, 284, 292, 300)] == [0, 1, 3, 421, 424, 436, 448]
    for n in (0, 301):
        with pytest.raises(ValueError):
            mp4_index(n)


def test_extract_and_open_coco_image_through_relative_links(tmp_path, monkeypatch):
    class Capture:
        current = -1

        def get(self, prop):
            return {3: 3840, 4: 2160, 5: 15, 7: 450}[prop]

        def grab(self):
            self.current += 1
            return True

        def retrieve(self):
            return True, np.full((16, 16, 3), self.current, dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: Capture())
    raw = tmp_path / "raw"
    zone = raw / "110.sample"
    (zone / "labels").mkdir(parents=True)
    rows = [video_row(n) for n in (1, 2, 3, 4)]
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        (zone / row["label_file"]).write_text("<annotation/>")
    frames = tmp_path / "processed" / "aihub110-frames"
    assert extract_frames(manifest, zone, frames, 2) == 2
    assert not (frames / frame_path(rows[1])).exists()
    items, issues = collect_child_zone(manifest, raw, zone.name, ["test"],
                                       {"2020_11_05_13_02": "test"}, 2, frames)
    dest = frames.parent / "dataset"
    selected = {"test": items["test"]["background"]}
    write_dataset(dest, selected, issues, ["test"], "person", ["file_name"], [], {},
                  image_sources=[zone, frames])
    links = dest / "images"
    assert all(p.is_symlink() and not p.readlink().is_absolute() for p in links.iterdir())
    assert (links / zone.name / rows[0]["label_file"]).samefile(zone / rows[0]["label_file"])
    third = selected["test"][1]
    assert Path(third["file_name"]) == Path(frames.name) / frame_path(rows[2])
    assert third["row"]["mp4_index"] == 3
    assert cv2.imread(str(links / third["file_name"])).mean() == 3
