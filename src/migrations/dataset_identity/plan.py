"""실행 전 복원·참조·목적지 근거를 고정한다. 실제 디렉터리는 변경하지 않는다."""

import json
import os
import shutil
import sqlite3
import subprocess
from collections import defaultdict
from pathlib import Path

from src.migrations.dataset_identity.batches import (
    BACKUP,
    BASE,
    HEAD,
    REPLICAS,
    atomic_text,
    csv_text,
    require,
)

from data.registry import REGISTRY, RUN_INPUTS, Registry
from utils.file_io import read_csv, read_json, read_yaml, sha256_file, write_json

PLAN = BASE / "rename-plan.csv"
STATE = BASE / "physical"
SMOKE = "aihub101-ped-mini-2split"
FULL = "detect-person-110-100k-640-2split-v2"


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def check_baseline():
    require(
        git("rev-parse", "HEAD") == HEAD and git("branch", "--show-current") == "feat/phase2-eval",
        "작업 기준 변경",
    )
    require(
        not git("status", "--porcelain", "--", "data/processed", "configs/data", ".dvcignore"),
        "포인터 또는 설정 변경 감지",
    )
    require(not (BASE / "physical-started").exists(), "이미 물리 이동을 시작함")
    require(
        (BASE / "runs-before.json").read_bytes() == (BASE / "runs-regression.json").read_bytes(),
        "원본 기록 변경",
    )
    require(read_json(BACKUP / "dvc-status.log") == {}, "복원 DVC 상태 변경")
    require(read_yaml(REGISTRY)["batches"] == list("ABCD"), "배치 검증 누락")
    for batch in "ABCD":
        require((BASE / batch / "lookup.json").is_file(), "이전 조회 검증 누락")
    require(
        (BACKUP / "fo/restore.json").is_file() and (BACKUP / "fo/app-check.json").is_file(),
        "검수 복구 검증 누락",
    )
    live = read_json(BACKUP / "fo/current.json")
    require(live["hashes"] == read_json(BACKUP / "fo/restore.json")["original"], "검수 DB 변경")
    with sqlite3.connect("file:outputs/mlflow/mlflow.db?mode=ro", uri=True) as db:
        require(
            db.execute("select count(*) from runs where status='RUNNING'").fetchone()[0] == 0,
            "실행 중인 MLflow Run 존재",
        )
    for path in Path("outputs/runs/detect").glob("*/run.json"):
        require(read_json(path)["status"] == "completed", "진행 중인 실행 존재")
    v = BASE / "isolated/outputs/verification"
    require(read_json(v / "resume.json")["execution"]["status"] == "completed", "재개 실패")
    require(read_json(v / "compare.json")["changes"]["unchanged"] == 27389, "비교 차이")
    require(read_json(v / "index-54.json")["links"] == 397, "색인 누락")
    require(
        read_json(v / "rollback.json")["metrics"] == read_json(v / "replay.json")["metrics"],
        "복구 지표 불일치",
    )
    require("All checks passed" in (BASE / "phase6-a-ruff.log").read_text(), "검사 실패")
    require(shutil.disk_usage(".").free > 100 * 1024**3, "복원 여유 공간 부족")


def order(name):
    return 0 if name == SMOKE else 1 if name == FULL else 2


def main():
    check_baseline()
    STATE.mkdir(exist_ok=True)
    for f in (REGISTRY, RUN_INPUTS, Path(".dvcignore"), Path("docker/compose.yaml")):
        dest = STATE / f.name
        if dest.exists():
            require(dest.read_bytes() == f.read_bytes(), "기준 파일 변경")
        else:
            shutil.copy2(f, dest)
    registry = Registry.load()
    source = read_csv(BASE / "datasets.csv")
    inputs = read_csv(RUN_INPUTS)
    reverse = defaultdict(set)
    for ds in source:
        path = Path(ds["path"])
        for r in source:
            if ds is r:
                continue
            other = Path(r["path"])
            if (other / "images").is_dir() and (other / "images").resolve().is_relative_to(
                path.resolve()
            ):
                reverse[ds["name"]].add(r["name"])
            for target in read_json(BASE / "trees" / (r["name"] + ".json"))["links"].values():
                if ds["name"] in Path(target.removeprefix("link:")).parts:
                    reverse[ds["name"]].add(r["name"])
    rows = []
    for ds in sorted(source, key=lambda d: (order(d["name"]), d["profile"] != "smoke", d["name"])):
        name = ds["name"]
        path = Path(ds["path"])
        require(
            path.is_dir() and not path.is_symlink() and (BACKUP / "snapshot" / path).is_dir(),
            f"복구 원본 누락 {name}",
        )
        if ds["pointer"]:
            require(
                sha256_file(Path(ds["pointer"])) == sha256_file(BACKUP / ds["pointer"]),
                "포인터 바이트 불일치",
            )
        entry = registry.resolve(name).row if ds["status"] == "verified" else None
        related = [r for r in inputs if r["original_ref"] == name]
        eligible = bool(entry and name not in REPLICAS)
        new_name = entry["canonical_name"] if entry else ""
        new = path.with_name(new_name) if new_name else None
        config = Path("configs/data") / (name + ".yaml")
        metadata = path.parent / "metadata" / name
        reason = ds["decision"]
        if eligible:
            destinations = [
                new,
                new.with_suffix(".dvc"),
                metadata.with_name(new_name),
                config.with_name(new_name + ".yaml"),
                config.with_name(new_name + ".yaml.dvc"),
            ]
            require(not any(os.path.lexists(t) for t in destinations), f"경로 충돌 {name}")
            require(entry["dataset_digest"] == ds["dataset_digest"], "전체 지문 불일치")
            if config.is_file():
                require(sha256_file(config) == sha256_file(BACKUP / config), "학습 설정 변경")
                require(Path(read_yaml(config)["path"]).samefile(path), "학습 경로 불일치")
            require(
                all(r["status"] == "verified" and r["uid"] == entry["uid"] for r in related),
                "미확인 실행 존재",
            )
            reason = "복원·지문·참조 일치"
        deps = {
            "links": json.loads(ds["links"]),
            "consumers": sorted(reverse[name]),
            "config": str(config) if config.exists() else None,
            "metadata": str(metadata) if metadata.exists() else None,
            "registration": ds["fiftyone_id"],
            "split_plan": ds["split_plan"],
        }
        runs = {
            k: sorted({r["run_id"] for r in related if r["kind"] == k})
            for k in ("train", "eval", "compare")
        }
        runs["source_train"] = sorted(
            {r["source_train_run_id"] for r in related if r["source_train_run_id"]}
        )
        runs["mlflow"] = sorted({r["mlflow_run_id"] for r in related})
        rows.append(
            {
                "uid": ds["uid"],
                "profile": ds["profile"],
                "old_name": name,
                "new_name": new_name,
                "old_path": str(path),
                "new_path": str(new) if new else "",
                "dvc_pointer": ds["pointer"],
                "dvc_md5": ds["md5"],
                "pointer_commit": ds["pointer_commit"],
                "old_fingerprint": ds["dataset_digest"],
                "related_runs": json.dumps(runs, sort_keys=True),
                "dependencies": json.dumps(deps, ensure_ascii=False, sort_keys=True),
                "release_key": ds["release_key"],
                "validation_status": ds["status"],
                "stage": order(name) + 1 if eligible else "",
                "physical_status": "ready" if eligible else "held",
                "reason": reason,
                "rollback": "python src/migrations/dataset_identity/physical.py rollback "
                + ds["uid"]
                if eligible
                else "원본 경로 유지",
            }
        )
    require(
        len({r["new_path"] for r in rows if r["stage"]}) == len(registry.rows), "표준 경로 충돌"
    )
    atomic_text(PLAN, csv_text(rows))
    write_json(
        STATE / "baseline.json",
        {
            "commit": HEAD,
            "registry": sha256_file(REGISTRY),
            "plan": sha256_file(PLAN),
            "eligible": [r["uid"] for r in rows if r["stage"]],
            "inodes": {r["old_name"]: Path(r["old_path"]).stat().st_ino for r in rows},
        },
    )
    print("후보", len(rows), "승인", len(registry.rows), "보류", len(rows) - len(registry.rows))


if __name__ == "__main__":
    main()
