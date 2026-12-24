"""실행별 원본과 MLflow, Git, DVC 및 평가 비교의 사전 조건을 읽기 전용으로 대조한다."""

import hashlib
import sqlite3
import subprocess
import sys
from pathlib import Path

from data.fingerprint import fingerprint
from eval.comparison import _validate_input, check_comparable, load_completed_run
from tracking.provenance import collect, dataset_info
from utils.dataset_paths import recorded_path
from utils.file_io import read_json, read_yaml, sha256_file, write_json

BASE = Path("outputs/inventory")
BACKUP = BASE / "recovery-b2242be"
RUNS = Path("outputs/runs/detect")


def compare_tree(folder, hashes):
    files = {str(p.relative_to(folder)): p for p in folder.rglob("*") if p.is_file()}
    assert files.keys() == hashes.keys(), folder
    for name, value in hashes.items():
        assert sha256_file(files[name]) == value, name


def original_db():
    with sqlite3.connect("file:outputs/mlflow/mlflow.db?mode=ro", uri=True) as db:
        db.execute("attach database ? as backup", (f"file:{BACKUP}/mlflow.db?mode=ro",))
        tables = [
            "experiments",
            "runs",
            "tags",
            "metrics",
            "latest_metrics",
            "params",
            "datasets",
            "inputs",
            "input_tags",
            "logged_models",
            "model_versions",
        ]
        counts = {}
        for table in tables:
            counts[table] = db.execute(f"select count(*) from main.{table}").fetchone()[0]
            assert counts[table] == db.execute(f"select count(*) from backup.{table}").fetchone()[0]
            for a, b in (("main", "backup"), ("backup", "main")):
                assert (
                    db.execute(
                        f"select * from {a}.{table} except select * from {b}.{table} limit 1"
                    ).fetchone()
                    is None
                ), table
        return counts


def main(stage):
    db = sqlite3.connect(f"file:{BACKUP}/mlflow.db?mode=ro", uri=True)
    evidence = {"db": original_db(), "runs": {}, "inputs": {}}
    for folder, file in [
        (RUNS.parent, "runs"),
        (Path("outputs/reports"), "reports"),
        (Path("outputs/mlflow/artifacts"), "artifacts"),
    ]:
        compare_tree(folder, read_json(BACKUP / (file + "-sha256.json")))
    print("원본 실행·가중치·보고서·아티팩트와 DB 전체 일치", flush=True)
    runs = [read_json(path) for path in sorted(RUNS.glob("*/run.json"))]
    for r in runs:
        data = r["dataset"]
        ref = data["dvc"]
        path = Path(r["run_dir"])
        mid = r["mlflow"]["run_id"]
        tags = dict(db.execute("select key,value from tags where run_uuid=?", (mid,)))
        assert tags["local.run_id"] == r["run_id"] and tags["dataset"] == data["name"]
        assert (
            Path("outputs/mlflow/artifacts") / r["mlflow"]["experiment_id"] / mid / "artifacts"
        ).is_dir()
        inputs = db.execute(
            "select name,digest from inputs i join datasets d on d.dataset_uuid=i.source_id where i.destination_id=? and i.source_type='DATASET'",
            (mid,),
        ).fetchall()
        assert set(inputs) == {
            (data["name"] + ":" + s, data["version"][:8])
            for s in (r["splits"] if r["kind"] != "compare" else [])
        }, mid
        for ptr in [ref] + ([ref["images"]] if "images" in ref else []):
            content = subprocess.check_output(
                ["git", "show", ptr["git_revision"] + ":" + ptr["metadata_path"]]
            )
            assert hashlib.sha256(content).hexdigest() == ptr["metadata_sha256"]
        cfg = read_yaml(path / ".hydra/config.yaml")
        folder = recorded_path(data["path"], Path.cwd())
        if r["kind"] == "train":
            assert cfg["data"] == data["name"]
            assert data["annotations"] == {
                p.stem: sha256_file(p) for p in (folder / "annotations").glob("*.json")
            }
            assert read_json(BASE / "historical-train.json") == read_json(
                BASE / "checks" / (data["name"] + ".json")
            )
            for attempt in [r] + r["resumes"]:
                prov = attempt["provenance"]
                assert (
                    prov["dataset_hash"] == data["version"]
                    and prov["split_hash"] == data["split_hash"]
                )
                assert prov["model"] == r["model"]
                if "checkpoint" in attempt:
                    assert (
                        sha256_file(Path(attempt["checkpoint"]["path"]))
                        == attempt["checkpoint"]["sha256"]
                    )
        elif r["kind"] == "eval":
            assert cfg["dataset"] == data["name"] and cfg["split"] == r["split"]
            assert cfg["inference"]["limit"] is None
            info, metrics, _ = load_completed_run(path)
            current = dataset_info(folder, Path.cwd(), collect(folder, Path.cwd()))
            _validate_input(info, metrics, current, r["split"], 0.25, 0.50)
            assert current["annotations"] == data["annotations"]
            assert r["class_map"] == {"0": 1}
            if data["name"] not in evidence["inputs"]:
                fp = fingerprint(folder, split=r["split"], class_map=r["class_map"])
                assert (
                    fp["parts"]["val"]["dataset"]
                    == read_json(BASE / "checks" / (data["name"] + ".json"))["parts"]["val"][
                        "dataset"
                    ]
                )
                evidence["inputs"][data["name"]] = fp
            assert (
                metrics["counts"]["images"]
                == r["inference_summary"]["images"]
                == evidence["inputs"][data["name"]]["counts"]["val"]
            )
            for f, k in [
                ("predictions.json", "predictions_sha256"),
                ("matches.jsonl", "matches_sha256"),
                ("per_image.csv", "per_image_sha256"),
                ("slices.csv", "slices_sha256"),
            ]:
                assert sha256_file(path / f).startswith(r[k]), (path, f)
        else:
            m = []
            for side in r["source_models"].values():
                other = Path(side["evaluation_path"])
                record, metrics, _ = load_completed_run(other)
                assert record["run_id"] == side["evaluation_run_id"]
                assert record["mlflow_run_id"] == side["evaluation_mlflow_run_id"]
                assert record["metrics_sha256"] == side["metrics_sha256"]
                assert record["source_model"]["sha256"] == side["sha256"]
                assert record["protocol"] == r["protocol"] and record["dataset_info"] == data
                m.append(metrics)
            check_comparable(*m)
            assert sha256_file(path / "comparison.csv") == r["comparison_sha256"]
        evidence["runs"][r["run_id"]] = {
            "record_sha256": sha256_file(path / "run.json"),
            "mlflow": mid,
            "kind": r["kind"],
            "inputs": inputs,
        }
    assert len(evidence["runs"]) == evidence["db"]["runs"]
    write_json(BASE / f"runs-{stage}.json", evidence)
    print("검증 완료", evidence["db"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "before")
