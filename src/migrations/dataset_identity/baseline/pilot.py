import json
import os
from pathlib import Path as P

from data.identity import Identity
from data.registry import REGISTRY, RUN_INPUTS, Registry
from tracking.run_inputs import find
from utils.file_io import (
    read_csv,
    read_json,
    read_yaml,
    sha256_file,
    write_csv,
    write_json,
    write_yaml,
)

base = P("outputs/inventory")
bak = base / "recovery-b2242be"


def main():
    rep = read_json(base / "representative.json")
    for role, name in [
        ("eval", "detect-person-110-100k-640-2split-v2"),
        ("train", "detect-person-all-640"),
    ]:
        hist = read_json(base / ("historical-" + role + ".json"))
        cur = read_json(base / "checks" / (name + ".json"))
        assert hist == cur
        assert hist["fingerprints"]["dataset"] == rep[role]["dataset"]
        print(role, hist["counts"], hist["cross_split_images"], flush=True)
    p = P("data/processed/full/detect-person-110-100k-640-2split-v2")
    m = read_yaml(p / "metadata.yaml")
    assert m["resized_from"]["max_side"] == 640 and m["resized_from"]["images"] == 100000
    assert m["validation_exclusions"]["images"] == 2611
    assert sha256_file(p / "exclusions.csv") == m["exclusions_sha256"]
    assert sha256_file(p / "splits.yaml") == m["split_plan_sha256"]
    assert m["split_plan_sha256"].startswith(rep["eval"]["split_hash"])
    src = p.parent / m["parent_dataset"]
    for key, value in m["parent_hashes"].items():
        assert sha256_file(src / key).startswith(value)
    check = read_json(base / "historical-eval.json")
    assert check["cross_split_groups"] == check["cross_split_images"] == 0
    item = Identity("full", "aihub110", "person", 1, "100k", "long640", "filtered", "s2")
    uid = "ds-" + check["fingerprints"]["dataset"][:32]
    row = {
        **item.fields(),
        "uid": uid,
        "status": "verified",
        "aliases": [p.name],
        "path": str(p),
        "dataset_digest": check["fingerprints"]["dataset"],
        "split_digests": {k: v["dataset"] for k, v in check["parts"].items()},
        "manifest_sha256": check["manifest_sha256"],
        "metadata_sha256": sha256_file(p / "metadata.yaml"),
        "pointer_commit": rep["eval"]["pointer"]["git_revision"],
        "pointer_md5": rep["eval"]["pointer"]["content_hash"],
        "dataset_hash": rep["eval"]["dataset_hash"],
        "dvc_pointer": str(p.with_suffix(".dvc")),
        "pointer_sha256": sha256_file(p.with_suffix(".dvc")),
        "evidence_ref": "outputs/inventory/representative.json",
        "group_by": "source",
        "split_id": "assignment-" + check["fingerprints"]["splits"][:16],
    }
    reg = Registry([row], P("."))
    keys = [p.name, uid, item.release_key, item.canonical_name]
    refs = [reg.resolve(v) for v in keys]
    assert all(s == refs[0] for s in refs)
    assert refs[0].folder == p
    # 복원한 데이터는 검증했고, 현재 입력을 실제로 다시 읽는다.
    assert json.loads(json.dumps(refs[2].verify())) == check
    temp = base / "pilot"
    temp.mkdir(exist_ok=True)
    if not (temp / "outputs").is_symlink():
        (temp / "outputs").symlink_to(os.path.relpath(bak / "outputs", temp))
    write_yaml(temp / REGISTRY, {"schema_version": 1, "releases": [row]})
    (entry,) = [
        r for r in read_csv(base / "run-inputs.csv") if r["run_id"] == rep["eval"]["run_id"]
    ]
    record = P(entry["run_path"]) / "run.json"
    assert read_json(record)["run_id"] == entry["run_id"]
    original = sha256_file(record)
    entry.update(
        uid=uid,
        release_key=item.release_key,
        status="verified",
        split_digest=row["split_digests"]["val"],
        record_sha256=original,
    )
    write_csv(temp / RUN_INPUTS, list(entry), [entry])
    for key in keys + [entry["run_id"]]:
        assert list(find(Registry.load(temp), key)) == [entry]
    assert entry["source_train_run_id"] == rep["train"]["run_id"]
    summary = P("outputs/reports") / p.name / "summary.csv"
    (line,) = [r for r in read_csv(summary) if r["run_id"] == entry["run_id"]]
    assert line["source_checkpoint_sha256"] == rep["checkpoint"] == entry["checkpoint_digest"]
    metrics = record.with_name("metrics.json")
    assert rep["metrics"] == sha256_file(metrics)
    assert read_json(metrics)["counts"]["images"] == check["counts"]["val"]
    assert line["AP50"] == str(read_json(metrics)["coco"]["AP50"])
    assert sha256_file(record) == original
    write_json(
        base / "pilot-proof.json",
        {
            "aliases": keys,
            "uid": uid,
            "eval": entry["run_id"],
            "train": entry["source_train_run_id"],
            "record": original,
            "metrics": rep["metrics"],
            "report": sha256_file(summary),
            "digest": row["dataset_digest"],
        },
    )
    print("양방향 조회 성공", item.release_key, uid)


if __name__ == "__main__":
    main()
