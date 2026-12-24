"""모든 프레임의 XML 번호·MP4 인덱스와 실제 소비 목록을 원본에 맞춘다."""

import csv
from pathlib import Path

from data.child_frames import frame_path, mp4_index
from data.child_zone import sample_frames
from data.fingerprint import frame_fingerprint
from utils.file_io import sha256_file, write_json

BASE = Path("outputs/inventory")
BAK = BASE / "recovery-b2242be"
RAW = Path("data/interim/raw-manifests/110/manifest.csv")
PAIRS = {
    "aihub110-frames": "detect-person-all",
    "detect-person-110-100k-frames": "detect-person-110-100k",
}


def main():
    with RAW.open(encoding="utf-8-sig") as f:
        source = [
            r
            for r in csv.DictReader(f)
            if r["media_type"] == "video_frame" and r["match_status"] == "matched"
        ]
    raw = {str(frame_path(r)): r for r in source}
    assert len(raw) == len(source)
    for name, parent in PAIRS.items():
        folder = Path("data/processed/full") / name
        files = {str(p.relative_to(folder)) for p in folder.rglob("*.jpg")}
        manifest = folder.parent / parent / "manifest.csv"
        if name == "aihub110-frames":
            assert files == {str(frame_path(r)) for r in sample_frames(source, 38)}
        clips = set()
        with manifest.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["media_type"] != "video_frame":
                    continue
                file = row["file_name"].split("/", 1)[1]
                files.remove(file)
                original = raw[file]
                assert row["source_clip"] == original["file_name"]
                assert row["video_id"] == original["video_id"]
                assert int(row["mp4_index"]) == mp4_index(int(original["label_image_id"]))
                clips.add(row["source_clip"])
                if parent == "detect-person-110-100k":
                    assert int(row["num_persons"]) > 0
        assert not files
        root = next(p for p in Path("data/raw").iterdir() if p.name.startswith("110."))
        assert all((root / c).is_file() for c in clips)
        before = frame_fingerprint(folder, manifest, name)
        after = frame_fingerprint(BAK / "restore" / folder, BAK / "restore" / manifest, name)
        assert before == after
        write_json(
            BASE / "frames" / (name + ".json"),
            {
                **before,
                "clips": len(clips),
                "manifest": str(manifest),
                "source_manifest_sha256": sha256_file(RAW),
            },
        )
        print(name, len(clips), before["frames"], flush=True)


if __name__ == "__main__":
    main()
