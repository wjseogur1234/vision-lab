"""백업한 외부 이미지와 COCO를 다시 대조한다. 원본 이미지 해시는 external.csv에서 읽는다."""

import csv
import json
import os
from pathlib import Path

from data.fingerprint import components, fingerprint, sample_id
from utils.file_io import read_csv, read_yaml, sha256_file, write_json

base = Path("outputs/inventory")
bak = base / "recovery-b2242be"
raw = bak / "snapshot/data/raw"


def main():
    raw_hashes = {r["file_name"]: r["sha256"] for r in read_csv(bak / "external.csv")}
    for ds in sorted(read_csv(base / "datasets.csv"), key=lambda r: r["profile"] != "smoke"):
        if ds["kind"] != "coco":
            continue
        path = Path(ds["path"])
        m = read_yaml(path / "metadata.yaml")
        if m.get("resized_from") or (os.getenv("ONLY101") and m.get("image_root") != "data/raw"):
            continue
        report = base / "checks" / (path.name + ".json")
        if report.exists() and (base / "restored" / report.name).exists():
            continue
        folder = bak / "restore" / path
        root = raw if m.get("image_root") == "data/raw" else folder / "images"
        rows = []
        assignments = []
        labels = []
        with (path / "manifest.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                key = sample_id(r)
                name = r["file_name"]
                value = (
                    raw_hashes[name]
                    if name.startswith(("101.", "110."))
                    else sha256_file(path / "images" / name)
                )
                assert len(value) == 64
                rows.append((key, value))
                assignments.append((key, r["split"]))
        for split in json.loads(ds["counts"]):
            file = f"annotations/{split}.json"
            labels.append((file, sha256_file(path / file)))
        original = components(rows, labels, assignments)
        verified = fingerprint(folder, root=root, group_by="source", strict=False)
        assert original == verified["fingerprints"]
        write_json(report, verified)
        write_json(base / "restored" / report.name, verified)
        print(path.name, verified["cross_split_images"], verified["cross_split_groups"], flush=True)


if __name__ == "__main__":
    main()
