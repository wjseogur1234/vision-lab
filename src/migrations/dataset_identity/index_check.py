"""원본 실행과 별개인 복제 루트에서만 보고서와 UID 색인을 다시 만든다."""

import re
from pathlib import Path
from urllib.parse import unquote

from src.migrations.dataset_identity.isolated_runs import OUT, guard

from data.registry import Registry
from tracking.run_index import build_index
from utils.file_io import read_csv, sha256_file, write_json


def main():
    guard()
    root = Path("outputs/runs/detect")
    reports = Path("outputs/reports")
    baseline = read_csv(root / "experiments.csv")
    original = {p: sha256_file(p) for p in root.glob("*/run.json")}
    previous = {r["run_id"] for r in baseline}
    assert len(previous) == len(original) == len(baseline)
    rows = read_csv(build_index(root))
    assert previous == {r["run_id"] for r in rows} and len(rows) == len(previous)
    immutable = ["dataset", "dataset_hash", "split_hash", "source_checkpoint_sha256"]
    for before, after in zip(baseline, rows, strict=True):
        assert all(before[k] == after[k] for k in ("run_id", *immutable))
        assert (root / after["record"]).is_file()
    assert all(sha256_file(p) == sha for p, sha in original.items())
    links = 0
    for p in [
        reports / "index.md",
        *reports.glob("*/leaderboard.md"),
        *reports.glob("*/metadata.md"),
        *reports.glob("*/comparison.md"),
    ]:
        for href in re.findall(r"\]\(([^)]+)\)", p.read_text()):
            if not href.startswith("http"):
                assert (p.parent / unquote(href)).exists(), (p, href)
                links += 1
    verified = [r for r in rows if r["input_status"] == "verified"]
    registry = Registry.load()
    for r in verified:
        row = registry.lookup(r["dataset_uid"])
        assert row == registry.lookup(r["release_key"]) == registry.lookup(r["dataset"])
    assert verified
    summaries = [
        r
        for p in reports.glob("*/summary.csv")
        if (p.parent / ".auto-index").is_file()
        for r in read_csv(p)
    ]
    comparisons = [
        r
        for p in reports.glob("*/summary.csv")
        if not (p.parent / ".auto-index").is_file()
        for r in read_csv(p)
    ]
    assert len(comparisons) == sum(r["kind"] == "compare" for r in rows)
    assert len(summaries) == sum(r["kind"] == "eval" for r in rows)
    assert all(r["report_status"] == "completed" for r in summaries)
    assert len(read_csv(reports / "dataset-inputs.csv")) == len(verified)
    assert rows == read_csv(build_index(root))
    proof = {
        "records": len(rows),
        "links": links,
        "evaluations": len(summaries),
        "verified": len(verified),
        "comparisons": len(comparisons),
    }
    write_json(OUT / f"index-{len(verified)}.json", proof)
    print(proof)


if __name__ == "__main__":
    main()
