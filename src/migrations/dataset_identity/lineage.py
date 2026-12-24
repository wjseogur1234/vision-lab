"""원본 기준 샘플·클래스·분할·검수 계보와 저장 해상도를 전수 대조한다."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

from data.child_zone import capture_group
from data.resize import target_size
from utils.file_io import read_csv, read_json, read_yaml, sha256_file, write_json

BASE = Path("outputs/inventory")
FULL = Path("data/processed/full")


def records(path):
    with path.open(encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def main():
    raw101 = {
        (r["label_file"], r["label_image_id"]): r["file_name"]
        for r in records(Path("data/interim/raw-manifests/101/manifest.csv"))
        if r["match_status"] == "matched"
    }
    raw110 = {
        r["label_file"]: r["file_name"]
        for r in records(Path("data/interim/raw-manifests/110/manifest.csv"))
        if r["match_status"] == "matched"
    }
    for ds in read_csv(BASE / "datasets.csv"):
        if ds["kind"] != "coco":
            continue
        path = Path(ds["path"])
        m = read_yaml(path / "metadata.yaml")
        plan = Path(m.get("splits_file") or m["split_plan"])
        doc = read_yaml(plan)
        plan_hash = sha256_file(plan)
        result = {"plan": str(plan), "sha256": plan_hash, "ratios": doc.get("ratios")}
        errors = Counter()
        if m.get("split_plan_sha256", plan_hash) != plan_hash:
            errors["분할안 해시 불일치"] += 1
        resized = m.get("resized_from")
        if resized:
            orig = FULL / resized["name"] / "manifest.csv"
            expected = {
                r["file_name"]: target_size(int(r["width"]), int(r["height"]), resized["max_side"])
                for r in records(orig)
            }
        groups = defaultdict(set)
        counts = Counter()
        names = set()
        sources = set()
        for r in records(path / "manifest.csv"):
            n = r["file_name"]
            split = r["split"]
            names.add(n)
            counts[split] += 1
            if resized and expected[n] != (int(r["width"]), int(r["height"])):
                errors["리사이즈 크기 불일치"] += 1
            source = r.get("source", "101")
            sources.add(source)
            if source == "101":
                if raw101.get((r["label_file"], r["label_image_id"])) != n.split("/", 1)[1]:
                    errors["101 원본 매칭 실패"] += 1
                if r["location"] not in doc["splits"][split]:
                    errors["장소 배정 불일치"] += 1
                for k in ("camera", "location"):
                    if r[k]:
                        groups[k, r[k]].add(split)
                    else:
                        errors["101 그룹 누락"] += 1
            elif source == "110":
                ref = r.get("source_clip") or n.split("/", 1)[1]
                if raw110.get(r["label_file"]) != ref:
                    errors["110 원본 매칭 실패"] += 1
                capture = capture_group(r["video_id"])
                if capture not in doc["child_zone"]["splits"][split]:
                    errors["촬영 묶음 배정 불일치"] += 1
                groups["capture", capture].add(split)
                groups["video", r["video_id"].casefold()].add(split)
            else:
                errors["미확인 출처"] += 1
        for (kind, _), ss in groups.items():
            if len(ss) > 1:
                errors[kind + " 중복"] += 1
        result.update(
            sources=sorted(sources),
            counts=counts,
            groups=Counter(f"{k}.{s}" for (k, _), ss in groups.items() for s in ss),
        )
        classes = m["source_category"]
        if not isinstance(classes, dict):
            classes = {"101": classes}
        if classes != {k: {"101": 7, "110": "person"}[k] for k in sources}:
            errors["클래스 불일치"] += 1
        if parent := m.get("parent_dataset"):
            old = path.parent / parent
            result["parent"] = parent
            with (old / "manifest.csv").open(encoding="utf-8-sig") as f:
                former = {r["file_name"] for r in csv.DictReader(f)}
            removed = former - names
            result["excluded"] = len(removed)
            if names - former:
                errors["부모에 없는 샘플"] += len(names - former)
            if removed:
                table = path / "exclusions.csv"
                if (
                    sha256_file(table) != m["exclusions_sha256"]
                    or {r["file_name"] for r in read_csv(table)} != removed
                ):
                    errors["제외 목록 불일치"] += 1
        if m.get("review") or m.get("review_sha256"):
            reference = m["review"]["parent"] if m.get("review") else m["parent_dataset"]

            def boxes(folder):
                doc = read_json(FULL / folder / "annotations/train.json")
                return {
                    r["id"]: (r["image_id"], r["category_id"], tuple(r["bbox"]))
                    for r in doc["annotations"]
                }

            a = boxes(reference)
            b = boxes(path.name)
            delta = (
                len(b.keys() - a.keys()),
                len(a.keys() - b.keys()),
                sum(a[k] != b[k] for k in a.keys() & b.keys()),
            )
            result["review_delta"] = delta
            if delta != (12, int(bool(m.get("review_sha256"))), 0):
                errors["검수 이력 불일치"] += 1
        result["errors"] = errors
        print(path.name, len(names), errors, flush=True)
        write_json(BASE / "lineage" / (path.name + ".json"), result)


if __name__ == "__main__":
    main()
