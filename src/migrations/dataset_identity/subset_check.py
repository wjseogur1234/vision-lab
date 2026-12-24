"""실제 검증 이미지 16장의 부분 추론을 전체 평가로 재사용할 수 없는지 확인한다."""

import subprocess

from src.migrations.dataset_identity.isolated_runs import KEY, OUT, guard

from data.fingerprint import fingerprint
from data.registry import Registry
from utils.file_io import read_json, sha256_file, write_json


def main():
    guard()
    selection = Registry.load().resolve(KEY)
    dest = OUT / "partial"
    prior = set(dest.glob("*/run.json"))
    options = [
        "model_id=yolox-s.ac01bdb4.best",
        f"dataset={selection.row['uid']}",
        "latency.enabled=false",
        f"output_root={dest}",
    ]
    subprocess.run(
        [
            "python",
            "scripts/infer/run_inference.py",
            *options,
            "inference.limit=16",
        ],
        check=True,
    )
    (record,) = set(dest.glob("*/run.json")) - prior
    before = sha256_file(record)
    data = read_json(record)
    part = data["dataset_inputs"]["evaluation"]
    predictions = read_json(record.parent / "predictions.json")
    ids = [item["image_id"] for item in predictions]
    assert len(ids) == part["images"] == 16
    checked = fingerprint(
        selection.folder,
        split="val",
        image_ids=ids,
        class_map=data["class_map"],
    )
    assert checked["parts"]["val"]["input"] == part["input_digest"]
    assert part["split_digest"] != selection.row["split_digests"]["val"]
    result = subprocess.run(
        [
            "python",
            "scripts/eval/evaluate.py",
            *options,
            f"run_dir={record.parent}",
            "tracking.kind=none",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode and (
        "부분 추론" in result.stderr or "평가 입력이 다릅니다" in result.stderr
    )
    assert not (record.parent / "metrics.json").exists() and sha256_file(record) == before
    assert set(dest.glob("*/run.json")) == prior | {record}
    write_json(
        OUT / "subset.json",
        {
            "images": ids,
            "digest": part["input_digest"],
            "blocked": result.returncode,
        },
    )


if __name__ == "__main__":
    main()
