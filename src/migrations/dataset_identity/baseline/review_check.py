"""복제 MongoDB에서 등록 ID, 뷰, 라벨과 평가 결과의 보존을 확인한다."""

import hashlib
import json
import os
import sys
from pathlib import Path

import bson
import yaml
from clone import clone_database


def digest(collection):
    sha = hashlib.sha256()
    fields = {
        k: 1
        for k in (
            "_id",
            "tags",
            "ground_truth",
            "split",
            "filepath",
            "image_id",
            "coco_id",
            "candidates",
            "added_v1",
            "reviewed",
            "num_persons",
        )
    }
    for item in collection.find({}, fields).sort("_id", 1):
        sha.update(bson.encode(item))
    return sha.hexdigest()


def main():
    db = clone_database()
    sys.path.insert(0, "/review")
    import fiftyone as fo
    from catalog import CURATED, check_registration, register, registration
    from common import DATASET_NAME, EVAL_DATASET, REVIEWED, VAL_HASH
    from ground_truth import check_dataset
    from results import import_results

    assert DATASET_NAME in CURATED and VAL_HASH == "748a563912a4"
    assert REVIEWED == DATASET_NAME.endswith("v3")
    audited = json.loads(Path("/state/audit.json").read_bytes())
    expected = {r["dataset_name"]: r["registration_id"] for r in audited}
    assert set(fo.list_datasets()) == set(expected)
    dataset = fo.load_dataset(DATASET_NAME)
    check_dataset(dataset)
    release = registration(DATASET_NAME)
    if release:
        check_registration(dataset, release)
        assert registration(release["release_key"]) == release
        assert registration(release["canonical_name"]) == release
        assert registration(release["uid"]) == release
        folder = Path("/") / release["path"]
        assert yaml.safe_load((folder / "metadata.yaml").read_bytes())["name"] == DATASET_NAME
        register(folder, folder.name, [], {})
    raw = db.datasets.find_one({"name": DATASET_NAME})
    assert str(raw["_id"]) == expected[DATASET_NAME]
    collection = db[raw["sample_collection_name"]]
    before = digest(collection)
    old_views = set(dataset.list_saved_views())
    old_results = dataset.info.get("evaluations", {}).copy()
    os.environ["REVIEW_RUNS"] = (
        "" if REVIEWED else ("2026-12-22-18-04-27-209096,2026-12-22-18-09-32-927870")
    )
    import_results(dataset, release)
    views = set(dataset.list_saved_views())
    results = dataset.info.get("evaluations", {})
    assert old_views <= views and all(results[k] == v for k, v in old_results.items())
    assert len(results) == (0 if REVIEWED else 2)
    if not REVIEWED:
        assert len(dataset.info["comparisons"]) == 1
    for version in results.values():
        assert dataset.has_sample_field(version["prediction_field"])
        assert dataset.has_sample_field(version["missed_field"])
        assert all(dataset.has_saved_view(v) for v in version["views"].values())
    import_results(dataset, release)
    assert views == set(dataset.list_saved_views()) and digest(collection) == before
    assert expected == {r["name"]: str(r["_id"]) for r in db.datasets.find()}
    label = os.environ.get("CHECK_STAGE", "phase5")
    Path(f"/state/{label}-{DATASET_NAME}.json").write_text(
        json.dumps(
            {
                "dataset_name": DATASET_NAME,
                "eval_dataset": EVAL_DATASET,
                "registration_id": expected[DATASET_NAME],
                "val": VAL_HASH,
                "review_digest": before,
                "count": len(dataset),
                "views": sorted(views),
                "evaluations": results,
                "comparisons": dataset.info.get("comparisons", {}),
            },
            indent=2,
        )
    )
    print(DATASET_NAME, len(dataset), len(views), len(results), before)


if __name__ == "__main__":
    main()
