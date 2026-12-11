import csv
import logging
import random
from collections import defaultdict
from pathlib import Path

import yaml
from tqdm import tqdm

from .child_zone import capture_group, sample_frames

logger = logging.getLogger(__name__)


def location_stats(manifest):
    stats = defaultdict(lambda: {"images": 0, "person_images": 0, "kinds": set(), "heights": set()})
    with manifest.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["match_status"] != "matched":
                continue
            item = stats[row["location"]]
            item["images"] += 1
            item["person_images"] += int(row["num_persons"] or 0) > 0
            item["kinds"].add(row["camera"][:2])
            item["heights"].add(row["height"])
    return dict(stats)


def score(stats, groups, targets, kinds, heights, min_locations, min_person_images):
    penalty = 0
    for index, group in enumerate(groups):
        seen_kinds = set().union(*(stats[name]["kinds"] for name in group))
        seen_heights = set().union(*(stats[name]["heights"] for name in group))
        penalty += len(kinds - seen_kinds) + len(heights - seen_heights)
        if index > 0:
            large = sum(stats[name]["person_images"] >= min_person_images for name in group)
            penalty += max(0, min_locations - large)
    counts = [sum(stats[name]["person_images"] for name in group) for group in groups]
    error = sum(abs(counts[i] - targets[i]) for i in range(len(groups))) / sum(targets)
    return penalty, error


def propose(stats, ratios, seed, trials, min_locations, min_person_images, kinds, heights):
    total = sum(item["person_images"] for item in stats.values())
    split_count = len(ratios)
    targets = [ratio * total for ratio in ratios]
    kinds, heights = set(kinds), {str(height) for height in heights}
    train_only = sorted(name for name in stats if stats[name]["kinds"] - kinds)
    names = sorted(name for name in stats if name not in train_only)
    rng = random.Random(seed)

    def evaluate(assign):
        groups = [list(train_only) if i == 0 else [] for i in range(split_count)]
        for name, index in assign.items():
            groups[index].append(name)
        return score(stats, groups, targets, kinds, heights, min_locations, min_person_images), groups

    best = None
    for _ in tqdm(range(trials), desc="분할 탐색", unit="회"):
        assign = {name: rng.choices(range(split_count), weights=ratios)[0] for name in names}
        current, _ = evaluate(assign)
        improved = True
        while improved:
            improved = False
            for name in names:
                for index in range(split_count):
                    if assign[name] == index:
                        continue
                    old, assign[name] = assign[name], index
                    candidate, _ = evaluate(assign)
                    if candidate < current:
                        current, improved = candidate, True
                    else:
                        assign[name] = old
            for i, first in enumerate(names):
                for second in names[i + 1:]:
                    if assign[first] == assign[second]:
                        continue
                    assign[first], assign[second] = assign[second], assign[first]
                    candidate, _ = evaluate(assign)
                    if candidate < current:
                        current, improved = candidate, True
                    else:
                        assign[first], assign[second] = assign[second], assign[first]
        if current[0] == 0 and (best is None or current[1] < best[0]):
            best = (current[1], [sorted(group) for group in evaluate(assign)[1]])
    logger.info("시도 %d회, 최소 오차 %s", trials, f"{best[0]:.4f}" if best else "없음")
    if best is None:
        raise ValueError("조건을 만족하는 배정을 찾지 못했습니다.")
    return best[1]


def group_summary(stats, group):
    return {
        "locations": len(group),
        "images": sum(stats[name]["images"] for name in group),
        "person_images": sum(stats[name]["person_images"] for name in group),
        "kinds": sorted(set().union(*(stats[name]["kinds"] for name in group))),
        "heights": sorted(set().union(*(stats[name]["heights"] for name in group))),
    }


def propose_capture_groups(manifest, frames_per_video, ratios, seed):
    """샘플링한 보행자 이미지 수를 기준으로 촬영 묶음을 배정한다."""
    stats = defaultdict(lambda: {"person_images": 0, "images": 0, "videos": set()})
    with manifest.open(encoding="utf-8", newline="") as stream:
        for row in sample_frames(csv.DictReader(stream), frames_per_video):
            video = row["video_id"].casefold()
            item = stats[capture_group(video)]
            item["person_images"] += int(row["num_persons"]) > 0
            item["images"] += 1
            item["videos"].add(video)
    if len(stats) < len(ratios):
        raise ValueError("분할에 필요한 촬영 묶음이 부족합니다.")

    allocated = {"person_images": 0, "images": 0}
    groups = {split: [] for split in ratios}
    summary = {split: {"groups": 0, "videos": 0, "images": 0, "person_images": 0} for split in ratios}
    order = sorted(stats)
    random.Random(seed).shuffle(order)
    for group in sorted(order, key=lambda g: stats[g]["person_images"], reverse=True):
        for key in allocated:
            allocated[key] += stats[group][key]
        # 보행자 목표에 가장 많이 못 미친 분할을 먼저 채운다.
        # 보행자가 없는 묶음은 전체 이미지 수로 배정한다.
        keys = ("person_images", "images") if stats[group]["person_images"] else ("images",)
        split = max(ratios, key=lambda s: tuple(
            ratios[s] * allocated[k] - summary[s][k] for k in keys
        ))
        groups[split].append(group)
        summary[split]["groups"] += 1
        summary[split]["videos"] += len(stats[group]["videos"])
        for key in allocated:
            summary[split][key] += stats[group][key]
    for split, names in groups.items():
        names.sort()
        summary[split]["background_images"] = summary[split]["images"] - summary[split]["person_images"]
    return groups, summary


def capture_plan(child, ratios, seed):
    """110 촬영 묶음 분할 안을 만든다. `child`는 분할 안의 `child_zone` 설정이다."""
    groups, summary = propose_capture_groups(
        Path(child["source_manifest"]), child["frames_per_video"], ratios, f"110:{seed}",
    )
    for split, counts in summary.items():
        logger.info("110 %s: %s", split, counts)
    return {**child, "unit": "capture_minute", "splits": groups, "summary": summary}


def location_plan(stats, manifest, ratios, seed, trials, min_locations, min_person_images,
                  kinds, heights, *, child=None):
    """101 장소 분할 안 문서를 만든다. `child`가 있으면 110 분할 안을 함께 넣는다."""
    # 통합 분할은 기준 seed에서 출처별 난수열을 만든다.
    location_seed = f"101:{seed}" if child else seed
    groups = propose(
        stats, list(ratios.values()), location_seed, trials, min_locations, min_person_images,
        kinds, heights,
    )
    plan = {
        "source_manifest": Path(manifest).as_posix(),
        "unit": "location",
        "ratios": ratios,
        "seed": seed,
        "min_locations": min_locations,
        "min_person_images": min_person_images,
        "splits": dict(zip(ratios, groups)),
    }
    if child:
        plan.update(required_kinds=kinds, required_heights=heights, trials=trials)
        plan["summary"] = {}
        for split, group in plan["splits"].items():
            summary = group_summary(stats, group)
            summary["background_images"] = summary["images"] - summary["person_images"]
            plan["summary"][split] = summary
        plan["child_zone"] = capture_plan(child, ratios, seed)
    return plan


def reuse_location_plan(plan, manifest, ratios, seed, child):
    """기존 101 장소 배정을 그대로 두고 110 분할 안만 새로 만든다."""
    if (not child or plan["source_manifest"] != Path(manifest).as_posix()
            or plan["ratios"] != ratios or plan["seed"] != seed):
        raise ValueError("기존 101 분할 안과 요청 조건이 다릅니다.")
    return {**plan, "child_zone": capture_plan(child, ratios, seed)}


def write_split_plan(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        stream.write("# scripts/data/propose_splits.py가 만든 안이다. 검토 후 고정한다.\n")
        yaml.safe_dump(document, stream, allow_unicode=True, sort_keys=False)
