"""확인한 영상 중복과 촬영 묶음을 따라 val만 줄인 파생본을 만든다."""

import csv
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from utils.file_io import read_yaml, sha256_file, write_csv, write_yaml

from .build_coco import write_config
from .catalog import refresh_for
from .child_zone import capture_group
from .dataset_input import read_dataset_inputs
from .dataset_output import write_annotations


def connected_videos(videos, pairs):
    """촬영 묶음 사이에 중복 영상 간선을 놓고 train에서 도달할 수 있는 val을 찾는다."""
    groups = {}
    for video, split in videos.items():
        group = capture_group(video)
        if groups.setdefault(group, split) != split:
            raise ValueError(f"촬영 묶음이 여러 분할에 있습니다: {group}")

    links = defaultdict(set)
    partners = defaultdict(set)
    for a, b in pairs:
        a, b = a.casefold(), b.casefold()
        if a == b or a not in videos or b not in videos:
            raise ValueError(f"잘못된 중복 영상 쌍: {a}, {b}")
        for left, right in ((a, b), (b, a)):
            links[capture_group(left)].add(capture_group(right))
            partners[left].add(right)

    seen = {group for group, split in groups.items() if split == "train"}
    pending = list(seen)
    while pending:
        new = links[pending.pop()] - seen
        seen.update(new)
        pending.extend(new)

    result = {}
    for video, split in videos.items():
        if split != "val" or capture_group(video) not in seen:
            continue
        direct = any(videos[p] == "train" for p in partners[video])
        reason = "direct_train_video_match" if direct else "connected_group_only"
        result[video] = (reason, "|".join(sorted(partners[video])))
    if not result:
        raise ValueError("학습 영상과 연결된 검증 영상이 없습니다.")
    return result


def _check_inputs(docs, rows, plan):
    """COCO와 manifest를 일대일로 대조하고 110의 실제 분할을 확인한다."""
    expected = {}
    for split, doc in docs.items():
        labels = doc["annotations"]
        counts = Counter(a["image_id"] for a in labels)
        ids = {im["id"] for im in doc["images"]}
        if len(ids) != len(doc["images"]) or len({a["id"] for a in labels}) != len(labels):
            raise ValueError(f"{split} COCO ID 중복")
        if counts.keys() - ids:
            raise ValueError(f"{split} 이미지 없는 라벨")
        for im in doc["images"]:
            name = im["file_name"]
            if name in expected:
                raise ValueError(f"중복 파일명: {name}")
            expected[name] = (split, counts[im["id"]])

    videos = {}
    assigned = {k: set(v) for k, v in plan["child_zone"]["splits"].items()}
    if assigned["train"] & assigned["val"]:
        raise ValueError("분할 계획에 중복 촬영 묶음이 있습니다.")
    for row in rows:
        name, split = row["file_name"], row["split"]
        if expected.pop(name, None) != (split, int(row["num_persons"])):
            raise ValueError(f"manifest와 COCO 불일치: {name}")
        if row["source"] == "110":
            video = row["video_id"].casefold()
            if capture_group(video) not in assigned[split]:
                raise ValueError(f"촬영 묶음 배정 불일치: {video}")
            videos[video] = split
    if expected:
        raise ValueError("manifest에 없는 이미지가 있습니다.")
    return videos


def _filter_val(doc, rows, excluded, original):
    lookup = {im["file_name"]: im["id"] for im in doc["images"]}
    kept, removed = [], {}
    for row in rows:
        video = row["video_id"].casefold()
        if row["source"] != "110" or video not in excluded:
            kept.append(row)
            continue
        if row["split"] != "val":
            raise ValueError("train은 제외할 수 없습니다.")
        reason, partner = excluded[video]
        name = row["file_name"]
        removed[name] = {
            "file_name": name,
            "image_id": lookup[name],
            "video_id": video,
            "capture_group": capture_group(video),
            "original_split": None,
            "reason": reason,
            "paired_video_id": partner,
            "num_persons": int(row["num_persons"]),
        }

    with (original / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            item = removed.get(row["file_name"])
            if item is not None:
                if item["original_split"] or row["split"] not in {"val", "test"}:
                    raise ValueError(f"원본 분할 충돌: {row['file_name']}")
                item["original_split"] = row["split"]
    if any(not item["original_split"] for item in removed.values()):
        raise ValueError("3분할 원본에 없는 제외 대상입니다.")

    ids = {item["image_id"] for item in removed.values()}
    images = [im for im in doc["images"] if im["id"] not in ids]
    if not images:
        raise ValueError("검증셋이 비었습니다.")
    labels = [a for a in doc["annotations"] if a["image_id"] not in ids]
    return dict(doc, images=images, annotations=labels), kept, list(removed.values())


def _counts(rows):
    return {
        "images": len(rows),
        "background_images": sum(int(r["num_persons"]) == 0 for r in rows),
        "boxes": sum(int(r["num_persons"]) for r in rows),
    }


def _update_counts(meta, plan, kept, removed):
    val = [r for r in kept if r["split"] == "val"]
    child = [r for r in val if r["source"] == "110"]
    videos = {r["video_id"].casefold() for r in child}
    groups = {capture_group(v) for v in videos}
    summary = _counts(child)
    summary["person_images"] = len(child) - summary["background_images"]
    meta["summary"]["val"] = _counts(val)
    if "source_summary" in meta:
        meta["source_summary"]["110"]["val"] = summary
    if "selection_summary" in meta:
        meta["parent_selection"] = {
            k: meta.pop(k) for k in ("selection", "positive_candidates", "unique_available", "excluded")
            if k in meta
        }
        meta["selection_summary"]["val"] = dict(
            summary, videos=len(videos), original_jpg=sum(r["media_type"] == "image" for r in child)
        )
    zone = plan["child_zone"]
    zone["splits"]["val"] = [g for g in zone["splits"]["val"] if g in groups]
    zone["summary"]["val"] = dict(summary, groups=len(groups), videos=len(videos))
    train = [r for r in kept if r["split"] == "train" and r["source"] == "110"]
    zone["summary"]["train"] = dict(
        _counts(train), groups=len(zone["splits"]["train"]),
        person_images=sum(int(r["num_persons"]) > 0 for r in train),
        videos=len({r["video_id"].casefold() for r in train}),
    )
    meta["validation_exclusions"] = dict(
        _counts(removed), reasons=dict(Counter(r["reason"] for r in removed)),
        video_ids=sorted({r["video_id"] for r in removed}),
        capture_groups=sorted({r["capture_group"] for r in removed}),
    )


def filter_dataset(source: Path, config_dir: Path, policy: Path, *, command: str):
    """train은 복사하고 이미지 폴더를 공유한다. 기존 데이터나 YAML은 덮어쓰지 않는다."""
    if not source.name.endswith("-2split") or not (source / "images").is_dir():
        raise ValueError(f"이미지 폴더가 있는 2분할 원본이 필요합니다: {source}")
    dest = source.with_name(source.name + "-v2")
    config = config_dir / f"{dest.name}.yaml"
    for path in (dest, config):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)

    meta = read_yaml(source / "metadata.yaml")
    original = source.with_name(meta["parent_dataset"])
    rules = read_yaml(policy)
    plan_file = Path(meta["splits_file"])
    digest = sha256_file(plan_file)
    if digest != rules["parent_split_sha256"] or digest != meta["split_plan_sha256"]:
        raise ValueError("제외 기준과 원본 분할 해시가 다릅니다.")
    if sha256_file(source / "manifest.csv") != meta["manifest_sha256"]:
        raise ValueError("원본 manifest 해시가 다릅니다.")
    train = Path("annotations/train.json")
    if sha256_file(original / train) != sha256_file(source / train):
        raise ValueError("원본과 train이 다릅니다.")
    plan = read_yaml(plan_file)
    docs, rows, hashes = read_dataset_inputs(source, ("train", "val"))
    videos = _check_inputs(docs, rows, plan)
    excluded = connected_videos(videos, rules["pairs"])
    val, kept, removed = _filter_val(docs["val"], rows, excluded, original)
    _update_counts(meta, plan, kept, removed)
    plan["parent_split_sha256"] = digest
    plan["exclusion_policy_sha256"] = sha256_file(policy)
    meta.update(
        name=dest.name,
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        command=command,
        parent_dataset=source.name,
        parent_hashes=hashes,
        parent_splits_file=str(plan_file),
        parent_split_sha256=digest,
        exclusion_policy=str(policy),
        exclusion_policy_sha256=plan["exclusion_policy_sha256"],
        image_root=str(dest / "images"),
        splits_file=str(dest / "splits.yaml"),
    )
    if "split_plan" in meta:
        meta["split_plan"] = meta["splits_file"]

    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        (root / "annotations").mkdir()
        shutil.copyfile(source / train, root / train)
        write_annotations(root / "annotations/val.json", val)
        write_csv(root / "manifest.csv", list(rows[0]), kept)
        write_csv(root / "exclusions.csv", list(removed[0]), removed)
        shutil.copyfile(source / "issues.csv", root / "issues.csv")
        (root / "images").symlink_to(Path("..") / source.name / "images")
        write_yaml(root / "splits.yaml", plan)
        meta["split_plan_sha256"] = sha256_file(root / "splits.yaml")
        meta["manifest_sha256"] = sha256_file(root / "manifest.csv")
        meta["exclusions_sha256"] = sha256_file(root / "exclusions.csv")
        write_yaml(root / "metadata.yaml", meta)
        root.rename(dest)
    write_config(
        config, dest, dest / "images", ["train", "val"], "person",
        generator="scripts/data/filter_validation.py",
    )
    refresh_for(dest)
    return meta
