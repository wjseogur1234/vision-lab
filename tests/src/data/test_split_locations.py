import csv
from pathlib import Path

import pytest
import yaml

from data.split_locations import (
    group_summary,
    location_plan,
    location_stats,
    propose,
    reuse_location_plan,
    write_split_plan,
)

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}
KINDS = ["BC", "SC"]
HEIGHTS = ["1080", "720"]


def test_location_stats_aggregates_only_matched_rows(tmp_path: Path):
    manifest = tmp_path / "manifest.csv"
    rows = [
        {"match_status": "matched", "location": "LocA", "camera": "BC01", "height": "1080", "num_persons": "2"},
        {"match_status": "matched", "location": "LocA", "camera": "SC02", "height": "720", "num_persons": "0"},
        {"match_status": "missing_media", "location": "LocA", "camera": "BC01", "height": "1080", "num_persons": "5"},
        {"match_status": "matched", "location": "LocB", "camera": "AY01", "height": "1080", "num_persons": "1"},
    ]
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    stats = location_stats(manifest)

    assert stats["LocA"] == {
        "images": 2,
        "person_images": 1,
        "kinds": {"BC", "SC"},
        "heights": {"1080", "720"},
    }
    assert stats["LocB"] == {
        "images": 1,
        "person_images": 1,
        "kinds": {"AY"},
        "heights": {"1080"},
    }


def _sample_stats() -> dict:
    return {
        "T1": {"images": 1000, "person_images": 700, "kinds": {"BC"}, "heights": {"1080"}},
        "T2": {"images": 1000, "person_images": 700, "kinds": {"SC"}, "heights": {"720"}},
        "V1": {"images": 200, "person_images": 150, "kinds": {"BC"}, "heights": {"1080"}},
        "V2": {"images": 200, "person_images": 150, "kinds": {"SC"}, "heights": {"720"}},
        "E1": {"images": 200, "person_images": 150, "kinds": {"BC"}, "heights": {"1080"}},
        "E2": {"images": 200, "person_images": 150, "kinds": {"SC"}, "heights": {"720"}},
        "AY_ONLY": {"images": 10, "person_images": 5, "kinds": {"AY"}, "heights": {"1080"}},
    }


def test_propose_meets_constraints_and_keeps_extra_kinds_in_train():
    stats = _sample_stats()
    groups = propose(
        stats=stats,
        ratios=[0.7, 0.15, 0.15],
        seed=0,
        trials=20,
        min_locations=2,
        min_person_images=100,
        kinds=["BC", "SC"],
        heights=["1080", "720"],
    )

    assert len(groups) == 3
    assert "AY_ONLY" in groups[0]
    assert set().union(*groups) == set(stats)
    for group in groups:
        summary = group_summary(stats, group)
        assert {"BC", "SC"} <= set(summary["kinds"])
        assert {"1080", "720"} <= set(summary["heights"])
    for eval_group in groups[1:]:
        large = sum(stats[name]["person_images"] >= 100 for name in eval_group)
        assert large >= 2


def test_propose_raises_when_constraints_impossible():
    stats = _sample_stats()
    with pytest.raises(ValueError):
        propose(
            stats=stats,
            ratios=[0.7, 0.15, 0.15],
            seed=0,
            trials=5,
            min_locations=10,
            min_person_images=100,
            kinds=["BC", "SC"],
            heights=["1080", "720"],
        )


def test_write_split_plan_writes_valid_yaml(tmp_path: Path):
    dest = tmp_path / "splits.yaml"
    doc = {"unit": "location", "splits": {"train": ["A"], "val": ["B"], "test": ["C"]}}

    write_split_plan(dest, doc)

    loaded = yaml.safe_load(dest.read_text(encoding="utf-8"))
    assert loaded == doc


def _write_child_manifest(path: Path) -> dict:
    rows = []
    for minute in range(6):
        video_id = f"2020_10_22_16_{minute:02}_walk_A"
        for frame in (1, 2):
            rows.append({
                "video_id": video_id,
                "match_status": "matched",
                "file_name": f"{video_id}/f_{frame}.jpg",
                "num_persons": int(frame == 1),
            })
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {"source_manifest": path.as_posix(), "dataset_folder": "110.sample", "frames_per_video": 2}


def test_location_plan_single_source_uses_plain_seed(tmp_path: Path):
    stats = _sample_stats()
    manifest = tmp_path / "101.csv"

    plan = location_plan(stats, manifest, RATIOS, 0, 20, 2, 100, KINDS, HEIGHTS)

    expected = propose(stats, list(RATIOS.values()), 0, 20, 2, 100, KINDS, HEIGHTS)
    assert plan == {
        "source_manifest": manifest.as_posix(),
        "unit": "location",
        "ratios": RATIOS,
        "seed": 0,
        "min_locations": 2,
        "min_person_images": 100,
        "splits": dict(zip(RATIOS, expected)),
    }


def test_location_plan_with_child_zone_adds_summary_and_capture_plan(tmp_path: Path):
    stats = _sample_stats()
    child = _write_child_manifest(tmp_path / "110.csv")

    plan = location_plan(stats, tmp_path / "101.csv", RATIOS, 0, 20, 2, 100, KINDS, HEIGHTS,
                         child=child)

    expected = propose(stats, list(RATIOS.values()), "101:0", 20, 2, 100, KINDS, HEIGHTS)
    assert plan["splits"] == dict(zip(RATIOS, expected))
    assert (plan["required_kinds"], plan["required_heights"], plan["trials"]) == (KINDS, HEIGHTS, 20)
    for split, group in plan["splits"].items():
        summary = plan["summary"][split]
        assert summary["locations"] == len(group)
        assert summary["background_images"] == summary["images"] - summary["person_images"]
    zone = plan["child_zone"]
    assert zone["unit"] == "capture_minute"
    assert zone["dataset_folder"] == "110.sample"
    assert sorted(g for names in zone["splits"].values() for g in names) == [
        f"2020_10_22_16_{minute:02}" for minute in range(6)
    ]


def test_reuse_location_plan_keeps_locations_and_checks_conditions(tmp_path: Path):
    manifest = tmp_path / "101.csv"
    child = _write_child_manifest(tmp_path / "110.csv")
    plan = {
        "source_manifest": manifest.as_posix(),
        "ratios": RATIOS,
        "seed": 0,
        "splits": {"train": ["B", "A"], "val": ["C"], "test": ["D"]},
        "child_zone": {"frames_per_video": 1},
    }

    updated = reuse_location_plan(plan, manifest, RATIOS, 0, child)

    assert updated["splits"] == plan["splits"]
    assert updated["child_zone"]["frames_per_video"] == 2
    assert plan["child_zone"] == {"frames_per_video": 1}
    for changed in [
        (plan, tmp_path / "other.csv", RATIOS, 0, child),
        (plan, manifest, {"train": 0.8, "val": 0.1, "test": 0.1}, 0, child),
        (plan, manifest, RATIOS, 1, child),
        (plan, manifest, RATIOS, 0, None),
    ]:
        with pytest.raises(ValueError, match="요청 조건이 다릅니다"):
            reuse_location_plan(*changed)
