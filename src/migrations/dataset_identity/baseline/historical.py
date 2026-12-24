import hashlib
import json
import os
import sqlite3
import subprocess
from pathlib import Path as P

from data.fingerprint import fingerprint
from utils.file_io import read_json, read_yaml, sha256_file

out = P("outputs/inventory")
bak = out / "recovery-b2242be"
history = bak / "history"
env = {**os.environ, "DVC_NO_ANALYTICS": "true"}


def run(*args, root=P(".")):
    return subprocess.check_output(args, cwd=root, env=env)


def checkout(commit, path, sha=None):
    data = run("git", "show", str(commit) + ":" + str(path))
    if sha:
        assert hashlib.sha256(data).hexdigest() == sha
    dest = history / path
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        assert dest.read_bytes() == data
    else:
        dest.write_bytes(data)
    return dest


def main():
    if not history.exists():
        history.mkdir()
        run("dvc", "init", "--no-scm", root=history)
        run(
            "dvc",
            "cache",
            "dir",
            "--local",
            str((bak / "restore/.dvc/cache").absolute()),
            root=history,
        )
    records = [read_json(p) for p in sorted((bak / "outputs/runs/detect").glob("*/run.json"))]
    train = [r for r in records if r["kind"] == "train"]
    for r in train:
        ref = r["dataset"]["dvc"]
        for rev in [ref["git_revision"], r["provenance"]["git_commit"]]:
            checkout(rev, ref["metadata_path"], ref["metadata_sha256"])
        checkout(ref["git_revision"], "configs/data/detect-person-all-640.yaml.dvc")
    r = next(r for r in records if r["run_name"] == "2026-12-22-18-09-32-927870")
    src = r["source_model"]
    t = next(t for t in train if t["run_id"] == src["run_id"])
    assert t["mlflow"]["run_id"] == r["train_mlflow_run_id"]
    db = sqlite3.connect(f"file:{bak}/mlflow.db?mode=ro", uri=True)
    for item in (r, t):
        assert db.execute(
            "select status from runs where run_uuid=?", (item["mlflow"]["run_id"],)
        ).fetchone() == ("FINISHED",)
        assert sha256_file(bak / item["run_dir"] / ".hydra/config.yaml") == sha256_file(
            P(item["run_dir"]) / ".hydra/config.yaml"
        )
    for ref in (r["dataset"]["dvc"], r["dataset"]["dvc"]["images"]):
        for rev in (ref["git_revision"], r["git_commit"]):
            checkout(rev, ref["metadata_path"], ref["metadata_sha256"])
    checkout(r["git_commit"], "configs/data/detect-person-110-100k-640-2split-v2.yaml.dvc")
    checkout(r["git_commit"], src["checkpoint_path"] + ".dvc")
    checkout(r["git_commit"], "configs/eval/models.yaml")
    print("과거 포인터 대조 완료", flush=True)
    if not (history / src["checkpoint_path"]).is_file():
        (out / "historical-checkout.log").write_bytes(run("dvc", "checkout", root=history))
    assert json.loads(run("dvc", "status", "--json", root=history)) == {}
    assert (
        sha256_file(history / src["checkpoint_path"])
        == src["sha256"]
        == sha256_file(P(src["checkpoint_path"]))
    )
    assert sha256_file(P(r["run_dir"]) / "metrics.json") == r["metrics_sha256"]
    assert (
        read_yaml(history / "configs/eval/models.yaml")["models"][r["model_id"]]["weights"]
        == src["checkpoint_path"]
    )
    results = {}
    for record in [r, t]:
        data = record["dataset"]
        path = history / data["path"]
        image_root = path / "images"
        if record is r:
            if not image_root.is_symlink():
                image_root.symlink_to("../detect-person-110-100k-640/images")
        else:
            meta = read_yaml(path / "metadata.yaml")
            split = checkout(data["dvc"]["git_revision"], meta["splits_file"])
            assert sha256_file(split)[:12] == data["split_hash"]
        assert {p.stem: sha256_file(p) for p in (path / "annotations").glob("*.json")} == data[
            "annotations"
        ]
        fp = fingerprint(path, root=image_root, group_by="source", strict=False)
        (out / ("historical-" + record["kind"] + ".json")).write_text(json.dumps(fp, indent=2))
        results[record["kind"]] = {
            "run_id": record["run_id"],
            "mlflow": record["mlflow"]["run_id"],
            "config_sha256": sha256_file(P(record["run_dir"]) / ".hydra/config.yaml"),
            "pointer": data["dvc"],
            "dataset": fp["fingerprints"]["dataset"],
            "dataset_hash": data["version"],
            "split_hash": data["split_hash"],
            "git": record.get("git_commit") or record["provenance"]["git_commit"],
        }
        print(
            record["kind"],
            fp["counts"],
            fp["cross_split_images"],
            fp["cross_split_groups"],
            flush=True,
        )
    results["checkpoint"] = src["sha256"]
    results["metrics"] = r["metrics_sha256"]
    results["protocol"] = r["protocol"]
    (out / "representative.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
