"""격리된 과거 평가와 재현 평가를 공식 비교기로 비교한다."""

import json
import subprocess
from pathlib import Path

from src.migrations.dataset_identity.isolated_runs import EVAL, KEY, OUT, guard

from utils.file_io import read_json, sha256_file, write_json


def main():
    guard()
    replay = Path(read_json(OUT / "replay.json")["record"]).parent
    original = Path(EVAL)
    same = {}
    for name in ("metrics.json", "matches.jsonl", "per_image.csv", "slices.csv"):
        same[name] = sha256_file(original / name)
        assert same[name] == sha256_file(replay / name), name
    different, total = 0, 0
    with (
        (original / "predictions.json").open() as left,
        (replay / "predictions.json").open() as right,
    ):
        for a, b in zip(left, right, strict=True):
            if not a.startswith("{"):
                assert a == b
                continue
            x = json.loads(a.rstrip().rstrip(","))
            y = json.loads(b.rstrip().rstrip(","))
            different += x.pop("latency_ms") != y.pop("latency_ms")
            assert x == y
            total += 1
    assert total == 27389
    output = OUT / "comparison"
    previous = set(output.glob("*/metrics.json"))
    subprocess.run(
        [
            "python",
            "scripts/eval/compare_models.py",
            f"run_a={original}",
            f"run_b={replay}",
            f"dataset.ref={KEY}",
            "tracking.kind=none",
            f"output_root={output}",
        ],
        check=True,
    )
    (path,) = set(output.glob("*/metrics.json")) - previous
    result = read_json(path)
    assert result["conditions_matched"] and result["images"]["unchanged"] == total
    assert all(v["delta"] in (None, 0) for k in ("coco", "fixed") for v in result[k].values())
    write_json(
        OUT / "compare.json",
        {
            "identical": same,
            "latency_only": different,
            "images": total,
            "comparison": str(path),
            "changes": result["images"],
        },
    )


if __name__ == "__main__":
    main()
