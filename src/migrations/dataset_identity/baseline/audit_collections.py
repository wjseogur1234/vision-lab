"""검수 레코드 전체와 실제 COCO 라벨을 대조한다."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path as P

import bson
import yaml
from clone import clone_database


def main():
    db = clone_database()
    summary = []
    for row in db.datasets.find().sort("name", 1):
        name = row["name"]
        root = P("/data/processed/full") / name
        curated = name in [
            "detect-person-110-100k-640-2split-v2",
            "detect-person-110-100k-640-2split-v3",
        ]
        col = db[row["sample_collection_name"]]
        sample = col.find_one()
        gt = 0
        errors = Counter()
        stats = Counter()
        tags = Counter()
        h = hashlib.sha256()
        ids = hashlib.sha256()
        meta = yaml.safe_load((root / "metadata.yaml").read_bytes())
        imgroot = (
            P("/dataset/images")
            if curated
            else P("/data/raw")
            if meta.get("image_root") == "data/raw"
            else root / "images"
        )
        removed = set()
        if curated and name.endswith("v2") and P("/audit/removed.csv").exists():
            with P("/audit/removed.csv").open(encoding="utf-8-sig") as stream:
                removed = {
                    (int(r["image_id"]), int(r["annotation_id"])) for r in csv.DictReader(stream)
                }
        for split in ("train", "val", "test"):
            src = root / "annotations" / (split + ".json")
            if not src.is_file():
                continue
            coco = json.loads(src.read_bytes())
            labels = {c["id"]: c["name"] for c in coco["categories"]}
            imgs = {im["id"]: im for im in coco["images"]}
            boxes = defaultdict(list)
            for a in coco["annotations"]:
                if split == "train" and (a["image_id"], a["id"]) in removed:
                    continue
                boxes[a["image_id"]].append(a)
            for s in col.find(
                {"split": split},
                {
                    "_id": 1,
                    "coco_id": 1,
                    "image_id": 1,
                    "tags": 1,
                    "filepath": 1,
                    "ground_truth": 1,
                },
            ).sort("_id", 1):
                ids.update(s["_id"].binary)
                h.update(bson.encode(s))
                stats[split] += 1
                tags.update(s["tags"])
                iid = s.get("coco_id", s.get("image_id"))
                im = imgs.pop(iid, None)
                if im is None:
                    errors["id"] += 1
                    continue
                if P(s["filepath"]) != imgroot / im["file_name"]:
                    errors["path"] += 1
                det = s["ground_truth"]["detections"]
                gt += len(det)
                expected = boxes.pop(iid, [])
                if len(expected) != len(det):
                    errors["count"] += 1
                    continue
                for d, a in zip(det, expected):
                    w = im["width"]
                    v = im["height"]
                    if d["label"] != labels[a["category_id"]] or any(
                        abs(x / y - z) > 1e-6
                        for x, y, z in zip(a["bbox"], [w, v, w, v], d["bounding_box"])
                    ):
                        errors["box"] += 1
            if imgs or boxes:
                errors["missing"] += len(imgs) + len(boxes)
        assert sum(stats.values()) == col.count_documents({})
        report = {
            "registration_id": str(row["_id"]),
            "dataset_name": name,
            "eval_dataset": name if curated else "",
            "folder": str(root),
            "sample_id": str(sample["_id"]),
            "samples": sum(stats.values()),
            "counts": stats,
            "labels": gt,
            "views": [v["name"] for v in db.views.find({"_id": {"$in": row["saved_views"]}})],
            "evaluations": list(row.get("evaluations", {})),
            "prediction_fields": [
                s["name"] for s in row["sample_fields"] if s["name"].startswith("pred_")
            ],
            "tags": tags,
            "review_digest": h.hexdigest(),
            "ids_sha256": ids.hexdigest(),
            "removed": len(removed),
            "errors": errors,
        }
        print(name, gt, errors, len(report["views"]), flush=True)
        summary.append(report)
        P("/state/audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
