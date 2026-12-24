"""2026-12-24의 로컬 MLflow 3.18 SQLite 복사본을 전환하고 대조한다."""

import hashlib
import json
import os
import shutil
import sqlite3
import sys
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from data.registry import Registry
from tracking.run_inputs import find
from utils.dataset_paths import recorded_path
from utils.file_io import read_json, sha256_file

ROOT = Path("outputs/inventory/mlflow-names")
LIVE = Path("outputs/mlflow/mlflow.db")
BEFORE = ROOT / "before.db"
AFTER = ROOT / "after.db"
PLAN = ROOT / "plan.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(db, protected=False):
    """정렬한 전체 행을 대조한다. 모델 지표는 표시 이름만 별도로 확인한다."""
    require(db.execute("pragma integrity_check").fetchall() == [("ok",)], "SQLite 손상")
    require(not db.execute("pragma foreign_key_check").fetchone(), "외래 키 위반")
    tables = db.execute("select name from sqlite_master where type='table' order by name")
    result = {}
    for table, in tables:
        fields = "*"
        if protected:
            if table in {"tags", "input_tags", "experiment_tags", "datasets", "experiments"}:
                continue
            if table == "logged_model_metrics":
                fields = ",".join(
                    r[1] for r in db.execute("pragma table_info(logged_model_metrics)")
                    if r[1] != "dataset_name"
                )
        sha = hashlib.sha256()
        n = 0
        for n, row in enumerate(db.execute(f'SELECT {fields} FROM "{table}" ORDER BY rowid'), 1):
            sha.update(repr(row).encode() + b"\n")
        result[table] = [n, sha.hexdigest()]
    return result


def snapshot(path):
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        return fingerprint(db)


def artifacts(folder):
    return {str(p.relative_to(folder)): sha256_file(p) for p in folder.rglob("*") if p.is_file()}


@lru_cache
def label_hash(path):
    return sha256_file(path)


def references():
    registry = Registry.load()
    rows = {}
    for old in ("detect-person-all-640", "detect-person-all-640-2split-v2",
                "detect-person-110-100k-640-2split-v2"):
        for row in find(registry, old):
            folder = recorded_path(row["original_path"], Path.cwd()).resolve(strict=True)
            if row["status"] == "verified":
                selected = registry.resolve(row["uid"])
                require(folder == selected.folder.resolve(), old)
            else:
                require(old == folder.name == "detect-person-all-640", "보류 입력 변경")
            require(row["original_ref"] == old and row["snapshot_verified"].lower() == "true", old)
            annotation = folder / "annotations" / (row["split"] + ".json")
            require(label_hash(annotation) == row["annotation_sha256"], str(annotation))
            require(folder.with_suffix(".dvc").is_file(), str(folder))
            item = rows.setdefault(row["mlflow_run_id"], {
                "old": old, "path": str(folder.relative_to(Path.cwd())), "kind": row["kind"],
                "version": row["dataset_hash"], "run_id": row["run_id"], "splits": set(),
                "original_path": row["original_path"], "uid": row["uid"],
            })
            require(item["old"] == old and item["run_id"] == row["run_id"], old)
            item["splits"].add(row["split"])
    require(len(rows) == 59, "원본 실행 수 불일치")
    return rows


def convert(db, rows):
    require(db.execute("select count(*) from runs").fetchone() == (len(rows),), "실행 수 변경")
    groups = {}
    datasets = {}
    for rid, item in rows.items():
        old, path, kind = item["old"], item["path"], item["kind"]
        name = Path(path).name
        eid, title, run = db.execute(
            "select experiment_id,e.name,r.name from runs r join experiments e using(experiment_id) "
            "where run_uuid=? and status='FINISHED'", (rid,),
        ).fetchone()
        tags = dict(db.execute("select key,value from tags where run_uuid=?", (rid,)))
        require(tags["local.run_id"] == item["run_id"] and tags["kind"] == kind, rid)
        require(tags["dataset"] == old and tags["experiment.name"] == title, rid)
        require(title.startswith(old + "_"), title)
        target = name + title[len(old):]
        group = groups.setdefault(eid, {})
        if not group:
            group.update(previous=title, name=target, kind=kind, path=path, runs={})
        require((group["kind"], group["name"]) == (kind, target), "실험 분류 충돌")
        group["runs"][rid] = run
        version = item["version"]
        values = {"dataset": name, "dataset.name": name, "dataset.path": path,
                  "experiment.name": target, "dataset.previous_name": old,
                  "dataset.previous_path": item["original_path"], "dataset.dvc_path": path + ".dvc"}
        if item["uid"]:
            values["dataset.uid"] = item["uid"]
        if "dataset.version" in tags:
            require(tags["dataset.version"] == old + "@" + version, rid)
            values["dataset.version"] = name + "@" + version
        if kind == "eval":
            values["dataset.annotation_file"] = path + "/annotations/val.json"
            original, = db.execute(
                "select value from params where run_uuid=? and key='eval.annotation_file'", (rid,)
            ).fetchone()
            require(Path(original).samefile(values["dataset.annotation_file"]), rid)
        for key, value in values.items():
            if key in tags:
                require(key in {"dataset", "dataset.name", "dataset.version", "experiment.name"}, key)
                db.execute("update tags set value=? where key=? and run_uuid=?", (value, key, rid))
            else:
                db.execute("insert into tags(key,value,run_uuid) values(?,?,?)", (key, value, rid))
        inputs = db.execute(
            "select input_uuid,source_id from inputs where destination_id=? and source_type='DATASET'",
            (rid,),
        ).fetchall()
        splits = set()
        for iid, did in inputs:
            label, digest, source, experiment = db.execute(
                "select name,digest,dataset_source,experiment_id from datasets where dataset_uuid=?",
                (did,),
            ).fetchone()
            base, split = label.rsplit(":", 1)
            require(base == old and digest == version[:8] and eid == experiment, did)
            require(json.loads(source)["uri"] == (Path.cwd() / item["original_path"]).as_uri(), did)
            splits.add(split)
            datasets[did] = (name + ":" + split, (Path.cwd() / path).as_uri(), label, digest)
            change = db.execute(
                "update input_tags set value=? where input_uuid=? and name='dataset.version' and value=?",
                (name + "@" + version, iid, old + "@" + version),
            )
            require(change.rowcount == 1, iid)
        require(splits == (set() if kind == "compare" else item["splits"]), rid)
    require(len(datasets) == 4 and len(groups) == 5, "데이터셋 또는 실험 수 불일치")
    for eid, group in groups.items():
        db.execute("update experiments set name=? where experiment_id=?", (group["name"], eid))
        db.execute("insert into experiment_tags(key,value,experiment_id) values('kind',?,?)",
                   (group["kind"], eid))
    for did, (label, uri, old, digest) in datasets.items():
        db.execute("update datasets set name=?,dataset_source=? where dataset_uuid=?",
                   (label, json.dumps({"uri": uri}), did))
        db.execute("update logged_model_metrics set dataset_name=? where dataset_name=? and dataset_digest=?",
                   (label, old, digest))
    require(not db.execute(
        "select 1 from logged_model_metrics m where not exists (select 1 from datasets d "
        "where d.name=m.dataset_name and d.digest=m.dataset_digest and d.experiment_id=m.experiment_id)"
    ).fetchone(), "모델 지표 연결 실패")
    return groups


def prepare():
    require(not PLAN.exists() and not AFTER.exists(), "새 작업 폴더 필요")
    rows = references()
    files = artifacts(ROOT / "artifacts")
    require(files and files == artifacts(LIVE.parent / "artifacts"), "아티팩트 차이")
    before = snapshot(BEFORE)
    require(before == snapshot(LIVE), "백업 이후 운영 기록 변경")
    shutil.copyfile(BEFORE, AFTER)
    with closing(sqlite3.connect(AFTER)) as db, db:
        db.execute("pragma foreign_keys=on")
        protected = fingerprint(db, protected=True)
        groups = convert(db, rows)
        require(protected == fingerprint(db, protected=True), "원본 기록 변경")
    plan = {"groups": groups, "artifacts": files, "before": before, "after": snapshot(AFTER)}
    PLAN.write_text(json.dumps(plan, indent=2, ensure_ascii=False))
    print("검증 완료", len(rows), len(files), protected["metrics"])


def switch(path, rollback=False):
    """서버가 중지된 상태에서만 실행한다. 새 기록이 있으면 교체하지 않는다."""
    plan = read_json(PLAN)
    current, target = ("after", "before") if rollback else ("before", "after")
    require(artifacts(path.parent / "artifacts") == plan["artifacts"], "아티팩트 변경")
    require(not any(path.parent.glob(path.name + "-*")), "SQLite 사용 중")
    require(snapshot(path) == plan[current], "새 기록 또는 DB 변경 감지")
    tmp = path.with_suffix(".staged")
    require(not tmp.exists(), "기존 작업 파일 확인 필요")
    shutil.copyfile(BEFORE if rollback else AFTER, tmp)
    require(snapshot(tmp) == plan[target], "교체본 불일치")
    os.replace(tmp, path)
    print(path, target)


def main(action):
    if action == "prepare":
        prepare()
    elif action == "rehearse":
        path = ROOT / "mlflow.db"
        require(not path.exists(), "기존 시험 DB 확인 필요")
        shutil.copyfile(BEFORE, path)
        for rollback in (False, True, False):
            switch(path, rollback)
    elif action in ("apply", "rollback"):
        switch(LIVE, action == "rollback")
    elif action == "verify":
        plan = read_json(PLAN)
        require(snapshot(LIVE) == plan["after"], "운영 DB 불일치")
        require(artifacts(LIVE.parent / "artifacts") == plan["artifacts"], "아티팩트 불일치")
        print("운영 DB와 아티팩트 일치")
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main(*sys.argv[1:])
