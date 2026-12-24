"""분리된 FiftyOne 복제본에서만 등록명과 이미지 경로를 변경한다."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import yaml
from pymongo import MongoClient

ROOT = Path("/data/processed/full")
WORK = Path("/work")


def targets():
    registry = yaml.safe_load(Path("/registry/datasets.yaml").read_text())
    for row in registry["releases"]:
        if not row["fiftyone"]:
            continue
        for source in [row, *row.get("alias_history", {}).values()]:
            saved = source["fiftyone"]
            yield saved["previous_name"], saved["name"], row["canonical_name"], saved["registration_id"]
    for row in registry["holds"]:
        yield row["name"], row["name"], row["name"], None


def digest(collection):
    # ID, 태그, 라벨, 예측, 시각 등 경로 이외의 전체 BSON을 대조한다.
    h = hashlib.sha256()
    for batch in collection.find_raw_batches({}, {"filepath": 0}).sort("_id", 1):
        h.update(batch)
    return h.hexdigest()


def paths(collection, prefix, destination):
    h = hashlib.sha256()
    count = 0
    for row in collection.find({}, {"filepath": 1}).sort("_id", 1):
        path = row["filepath"]
        suffix = path.removeprefix(prefix)
        if suffix == path or suffix.startswith("/") or ".." in suffix.split("/"):
            raise ValueError(path)
        target = destination + suffix
        if not os.path.isfile(target) or not os.path.samefile(path, target):
            raise ValueError(target)
        h.update(row["_id"].binary + target.encode() + b"\0")
        count += 1
    return h.hexdigest(), count


def migrate(db):
    before = db.command("dbHash")
    if before["md5"] != os.environ["EXPECTED_DB_HASH"]:
        raise ValueError("복제 원본 불일치")
    mapping = list(targets())
    if set(db.datasets.distinct("name")) != {r[0] for r in mapping}:
        raise ValueError("등록 목록 불일치")
    if len({r[1] for r in mapping}) != len(mapping):
        raise ValueError("등록 이름 중복")
    report = {}
    changed = {"datasets"}
    for old, name, folder, expected in mapping:
        doc = db.datasets.find_one({"name": old, "slug": old})
        if not doc or (expected and str(doc["_id"]) != expected):
            raise ValueError(old)
        col = db[doc["sample_collection_name"]]
        dest = str(ROOT / folder / "images") + "/"
        prefix = str(ROOT / old / "images") + "/"
        if folder.startswith("aihub101-"):
            prefix = "/data/raw/"
        elif old in ("detect-person-110-100k-640-2split-v2", "detect-person-110-100k-640-2split-v3"):
            prefix = "/dataset/images/"
        sha = digest(col)
        path_sha, count = paths(col, prefix, dest)
        if not count:
            raise ValueError(old)
        if prefix != dest:
            changed.add(col.name)
            suffix = {"$substrBytes": ["$filepath", len(prefix.encode()), {"$strLenBytes": "$filepath"}]}
            result = col.update_many({}, [{"$set": {"filepath": {"$concat": [dest, suffix]}}}])
            if result.modified_count != count or digest(col) != sha:
                raise ValueError(f"샘플 변경 감지: {old}")
            if paths(col, dest, dest) != (path_sha, count):
                raise ValueError(f"경로 불일치: {old}")
        if old != name:
            fields = {"name": name, "slug": name}
            db.datasets.update_one({"_id": doc["_id"]}, {"$set": fields})
            if db.datasets.find_one({"_id": doc["_id"]}) != {**doc, **fields}:
                raise ValueError(name)
        report[name] = {
            "previous": old, "folder": folder, "registration_id": str(doc["_id"]),
            "samples": count, "views": len(doc["saved_views"]), "sha256": sha, "paths": path_sha,
            "results": [
                f["name"] for f in doc["sample_fields"] if f["name"].startswith(("eval_", "pred_"))
            ],
        }
        print(name, count, flush=True)
    after = db.command("dbHash")
    for key, value in before["collections"].items():
        if key not in changed and after["collections"][key] != value:
            raise ValueError(key)
    return {"before": before["md5"], "after": after["md5"], "datasets": report}


def main():
    folder = WORK / "clone"
    if not (folder / "WiredTiger").is_file() or (WORK / "report.json").exists():
        raise ValueError("새 복제본을 준비하세요.")
    with subprocess.Popen([
        "/usr/local/lib/python3.11/site-packages/fiftyone/db/bin/mongod",
        "--dbpath", str(folder), "--logpath", str(WORK / "clone.log"),
        "--port", "28181", "--bind_ip", "127.0.0.1", "--nounixsocket",
    ]) as server:
        try:
            with MongoClient("127.0.0.1", 28181) as client:
                client.admin.command("ping")
                if server.poll() is not None:
                    raise RuntimeError("복제 DB 시작 실패")
                result = migrate(client.fiftyone)
        finally:
            server.terminate()
    if server.returncode:
        raise RuntimeError("복제 DB 종료 실패")
    (WORK / "report.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
