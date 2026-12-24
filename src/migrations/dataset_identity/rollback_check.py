"""격리된 레지스트리를 잠시 비활성화하고 기존 이름·경로 및 보고서를 확인한다."""

from pathlib import Path

from src.migrations.dataset_identity.isolated_runs import EVAL, KEY, OUT, guard

from data.fingerprint import fingerprint
from data.registry import REGISTRY, Registry, select_dataset
from tracking.provenance import collect
from utils.dataset_paths import recorded_path
from utils.file_io import read_csv, read_json, sha256_file, write_json


def main():
    guard()
    row = Registry.load().lookup(KEY)
    name = row["aliases"][0]
    off = REGISTRY.with_suffix(".disabled")
    assert not off.exists()
    REGISTRY.rename(off)
    try:
        selected = select_dataset(name)
        assert not selected.row
        path = recorded_path(f"/app/data/processed/{name}", Path.cwd())
        assert path.samefile(selected.folder)
        record = read_json(Path(EVAL) / "run.json")
        assert collect(path, Path.cwd())["dataset_hash"] == record["dataset_hash"]
        fp = fingerprint(path, group_by="source")
        assert fp["fingerprints"]["dataset"] == row["dataset_digest"]
        summary = Path("outputs/reports") / name / "summary.csv"
        (match,) = [r for r in read_csv(summary) if r["run_id"] == record["run_id"]]
        assert sha256_file(summary.parent / match["metrics"]) == record["metrics_sha256"]
        write_json(
            OUT / "rollback.json",
            {
                "uid": row["uid"],
                "dataset": fp["fingerprints"]["dataset"],
                "run": record["run_id"],
                "metrics": record["metrics_sha256"],
            },
        )
    finally:
        off.rename(REGISTRY)
    assert select_dataset(KEY).row == row


if __name__ == "__main__":
    main()
