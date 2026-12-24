import csv
import hashlib
import json
import sqlite3
import subprocess
from collections import Counter
from pathlib import Path as P

import yaml

out = P("outputs/inventory")
bak = out / "recovery-b2242be"


def sha(p):
    if not p.is_file():
        return ""
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(name, rows):
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False, sort_keys=True)
                    if isinstance(v, (list, dict))
                    else v
                    for k, v in row.items()
                }
            )


def git(*args):
    return subprocess.run(["git", *args], text=True, capture_output=True, check=True).stdout.strip()


def main():
    if (out / "physical-started").exists() or (out / "A/validation.csv").exists():
        raise RuntimeError("배치 반영 이후에 최초 인벤토리를 덮어쓸 수 없습니다.")
    runs = {}
    inputs = []
    issues = []
    datasets = []
    db = sqlite3.connect(f"file:{bak}/mlflow.db?mode=ro", uri=True)
    ml = dict(db.execute("select run_uuid,artifact_uri from runs"))
    files = json.loads((bak / "runs-sha256.json").read_text())

    def digest(path):
        p = P(path)
        if p.is_relative_to("outputs/runs"):
            return files.get(str(p.relative_to("outputs/runs")), "")
        return sha(p)

    def issue(ref, reason, status="unverified"):
        issues.append({"ref": ref, "status": status, "reason": reason})

    for file in sorted(P("outputs/runs/detect").rglob("run.json")):
        run = json.loads(file.read_bytes())
        assert run["run_id"] not in runs
        runs[run["run_id"]] = run
    assert len(ml) == len(runs) == len({r["mlflow"]["run_id"] for r in runs.values()})
    for rid, r in runs.items():
        path = P(r["run_dir"])
        config = path / ".hydra/config.yaml"
        d = r["dataset"]
        mid = r["mlflow"]["run_id"]
        assert mid in ml
        assert config.is_file()
        assert sha(config) == digest(config)
        protocol = r.get("protocol", {})
        rows = []
        if r["kind"] == "train":
            for a, attempt in enumerate([r] + r.get("resumes", [])):
                for split, role in [("train", "train"), ("val", "validation")]:
                    rows.append(
                        (
                            role,
                            split,
                            a,
                            attempt.get("checkpoint", attempt["provenance"]["weights"]),
                            attempt["provenance"].get("git_commit"),
                        )
                    )
        elif r["kind"] == "eval":
            rows = [("evaluation", r["split"], 0, r["source_model"], r["git_commit"])]
        else:
            rows = [
                ("evaluation", r["split"], side, m, r["git_commit"])
                for side, m in r["source_models"].items()
            ]
        if "metrics_sha256" in r:
            assert digest(path / "metrics.json") == r["metrics_sha256"]
        for role, split, a, model, commit in rows:
            source = model.get("run_id")
            if source:
                assert source in runs and runs[source]["kind"] == "train"
            cp = model.get("checkpoint_path", model.get("path", ""))
            ch = digest(cp)
            ok = bool(ch and ch == model.get("sha256"))
            if not ok:
                issue(rid, "가중치 파일 또는 원본 해시 불일치 " + cp, "conflict")
            inputs.append(
                {
                    "tracking_store": "local-mlflow",
                    "run_id": rid,
                    "mlflow_run_id": mid,
                    "kind": r["kind"],
                    "role": role,
                    "attempt": a,
                    "original_ref": d["name"],
                    "original_path": d["path"],
                    "uid": "",
                    "release_key": "",
                    "split": split,
                    "split_digest": "",
                    "config_ref": str(config),
                    "config_sha256": sha(config),
                    "status": "unverified" if ok else "conflict",
                    "source_train_run_id": source or "",
                    "checkpoint_digest": ch,
                    "checkpoint_ref": cp,
                    "eval_protocol_ref": str(path / "run.json") + "#protocol" if protocol else "",
                    "dataset_hash": d["version"],
                    "split_hash": d["split_hash"],
                    "annotation_sha256": d["annotations"][split],
                    "git_commit": commit,
                    "pointer_commit": d["dvc"].get("git_revision"),
                    "pointer_md5": d["dvc"].get("content_hash"),
                    "metrics_sha256": r.get("metrics_sha256"),
                    "evaluation_run_id": model.get("evaluation_run_id", ""),
                    "run_path": str(path),
                    "artifact_ref": ml[mid].split(":/")[-1]
                    if ml[mid].startswith("mlflow-artifacts:")
                    else "복제 저장소",
                }
            )
    write("run-inputs.csv", inputs)
    print("실행", len(runs), len(inputs), Counter(i["status"] for i in inputs), flush=True)
    for folder in sorted(P("data/processed").glob("*/*")):
        if not folder.is_dir() or folder.name == "metadata" or folder.is_symlink():
            continue
        name = folder.name
        ptr = folder.with_name(name + ".dvc")
        meta = folder / "metadata.yaml"
        m = yaml.safe_load(meta.read_bytes()) if meta.exists() else {}
        info = {
            "profile": folder.parent.name,
            "name": name,
            "path": str(folder),
            "state": "현존",
            "kind": "coco" if m else "frames",
            "status": "unverified",
            "pointer": str(ptr) if ptr.is_file() else "",
            "pointer_commit": git("log", "-1", "--format=%H", "--", str(ptr))
            if ptr.is_file()
            else "",
            "md5": yaml.safe_load(ptr.read_bytes())["outs"][0]["md5"] if ptr.is_file() else "",
            "sources": m.get("source_category"),
            "image_root": m.get("image_root"),
            "split_plan": m.get("splits_file"),
            "links": [
                str(p.relative_to(folder)) + " → " + str(p.readlink())
                for p in [folder / "images", *(folder / "images").glob("*")]
                if p.is_symlink()
            ],
            "manifest_sha256": sha(folder / "manifest.csv"),
            "metadata_sha256": sha(meta),
            "counts": {},
            "annotation_counts": {},
            "annotations": {},
            "runs": sorted({i["run_id"] for i in inputs if i["original_ref"] == name}),
        }
        if m:
            image_root = P("data/raw") if m.get("image_root") == "data/raw" else folder / "images"
            counts = Counter()
            missing = 0
            for row in csv.DictReader((folder / "manifest.csv").open(encoding="utf-8-sig")):
                counts[row["split"]] += 1
                missing += not (image_root / row["file_name"]).is_file()
            for f in sorted((folder / "annotations").glob("*.json")):
                info["annotations"][f.stem] = sha(f)
                if f.stem not in {"train", "val", "test"}:
                    continue
                obj = json.loads(f.read_bytes())
                info["counts"][f.stem] = len(obj["images"])
                info["annotation_counts"][f.stem] = len(obj["annotations"])
                assert len(obj["images"]) == counts[f.stem]
            info["images"] = sum(counts.values()) - missing
            info["missing"] = missing
            assert m["name"] == name and not missing
        else:
            info["images"] = sum(1 for p in folder.rglob("*") if p.is_file())
            issue(name, "프레임 저장소의 영상 계보와 소비자 확인 필요")
        for item in datasets:
            if (
                info["manifest_sha256"]
                and item["manifest_sha256"] == info["manifest_sha256"]
                and item["annotations"] == info["annotations"]
            ):
                issue(name, "동일한 정답과 배정표 " + item["name"] + "의 이미지 대조 필요")
        for i in inputs:
            if i["original_ref"] == name and i["pointer_md5"] != info["md5"]:
                issue(name, "과거 DVC 객체 " + i["pointer_md5"] + " 별도 복원 필요")
                break
        print(name, info["images"], flush=True)
        datasets.append(info)
    fo = json.loads((bak / "fo/audit.json").read_bytes())
    assert len(fo) == 17
    for ds in datasets:
        hit = [f for f in fo if f["dataset_name"] == ds["name"]]
        assert len(hit) <= 1
        ds["fiftyone_id"] = hit[0]["registration_id"] if hit else ""
        if not hit:
            issue(
                ds["name"], "smoke 검수 제외" if ds["profile"] == "smoke" else "COCO 미등록 프레임"
            )
        elif hit[0]["samples"] != ds["images"] or hit[0]["errors"]:
            issue(ds["name"], "검수 데이터 대조 필요", "conflict")
    for i in inputs:
        assert sum(d["name"] == i["original_ref"] for d in datasets) == 1
    write("datasets.csv", datasets)
    write("conflicts.csv", issues)
    write("fiftyone.csv", fo)
    print(Counter(d["profile"] for d in datasets), len(fo), len(issues), flush=True)
    for name in ["datasets", "run-inputs", "conflicts", "fiftyone"]:
        dest = bak / (name + "-initial.csv")
        if not dest.exists():
            dest.write_bytes((out / (name + ".csv")).read_bytes())


if __name__ == "__main__":
    main()
