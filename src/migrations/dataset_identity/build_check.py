"""격리 경로에서 실제 101 원본 일부로 신규 생성과 충돌 차단을 시험한다."""

import csv
import subprocess
from collections import Counter
from pathlib import Path

from src.migrations.dataset_identity.isolated_runs import OUT, guard

from data.fingerprint import fingerprint
from train.checks import check_dataset
from utils.file_io import read_yaml, sha256_file, write_csv, write_json


def main():
    guard()
    manifest = Path("data/interim/selected.csv")
    rows, counts = [], Counter()
    source = Path("data/processed/full/aihub101-ped-2split/manifest.csv")
    with source.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            split = row.pop("split")
            if counts[split] >= 10 or not int(row["num_persons"]):
                continue
            row["file_name"] = row["file_name"].split("/", 1)[1]
            row["match_status"] = "matched"
            rows.append(row)
            counts[split] += 1
    assert counts == {"train": 10, "val": 10}
    write_csv(manifest, list(rows[0]), rows)
    args = [
        "python",
        "scripts/data/build_coco.py",
        "dataset_scope=smoke",
        f"manifest={manifest}",
        "release=3",
        "background_ratio=0",
    ]
    name = "aihub101-person-mini-s2-location-v3"
    path = Path("data/processed/smoke") / name
    config = Path("configs/data") / f"{name}.yaml"
    if not path.exists():
        subprocess.run(args, check=True)
    release = read_yaml(path / "release.yaml")
    assert check_dataset(config, Path("data/raw")) == path.resolve()
    report = fingerprint(path, group_by="location")
    assert report["fingerprints"] == release["fingerprints"] and report["counts"] == counts
    before = sha256_file(config)
    repeated = subprocess.run(args, capture_output=True, text=True, check=False)
    assert repeated.returncode and "충돌" in repeated.stderr and sha256_file(config) == before
    assert not path.with_name(name[:-1] + "4").exists()
    write_json(
        OUT / "new-dataset.json",
        {
            "release": release,
            "config": before,
            "collision_exit": repeated.returncode,
        },
    )


if __name__ == "__main__":
    main()
