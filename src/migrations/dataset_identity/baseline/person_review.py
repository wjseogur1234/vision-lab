"""운영 검수본을 읽기만 한다. ID와 전체 샘플 BSON·저장 뷰의 대조값을 출력한다."""

import hashlib
import json
from pathlib import Path

import yaml
from pymongo import MongoClient


def main():
    log = Path("/state/.fiftyone/var/lib/mongo/log/mongo.log")
    port = next(
        json.loads(line)["attr"]["port"]
        for line in reversed(log.read_text().splitlines()) if "Waiting for connections" in line
    )
    releases = yaml.safe_load(Path("/registry/datasets.yaml").read_bytes())["releases"]
    result = {}
    with MongoClient("127.0.0.1", port, serverSelectionTimeoutMS=3000) as client:
        db = client.fiftyone
        before = db.command("dbHash")["collections"]
        for name in ("person", "person-2split", "aihub101-ped", "aihub101-ped-2split"):
            row, = [r for r in releases if name in r["aliases"]]
            source = row.get("replicas", {}).get(name) or row.get("alias_history", {}).get(name) or row
            doc = db.datasets.find_one({"name": source["fiftyone"]["name"]})
            assert str(doc["_id"]) == source["fiftyone"]["registration_id"]
            samples = db[doc["sample_collection_name"]]
            sha = hashlib.sha256()
            for batch in samples.find_raw_batches({}).sort("_id", 1):
                sha.update(batch)
            ids = doc["saved_views"]
            views = list(db.views.find({"_id": {"$in": ids}}, {"name": 1}).sort("_id", 1))
            assert len(views) == len(ids)
            first = samples.find_one()
            assert Path(first["filepath"]).is_file()
            count = samples.count_documents({})
            assert count == sum(row["counts"].values())
            result[name] = {
                "id": str(doc["_id"]), "uid": row["uid"], "samples": count,
                "sample_sha256": sha.hexdigest(), "representative": str(first["_id"]),
                "views": {str(v["_id"]): v["name"] for v in views},
                "evaluations": list(doc.get("evaluations", {})),
                "tagged": samples.count_documents({"tags.0": {"$exists": True}}),
                "managed": doc["sample_collection_name"],
            }
        assert db.command("dbHash")["collections"] == before
        print(json.dumps({
            "hashes": before, "registrations": result, "all": db.datasets.count_documents({}),
        }, sort_keys=True))


if __name__ == "__main__":
    main()
