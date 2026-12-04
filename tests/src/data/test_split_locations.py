import csv
from pathlib import Path

import pytest
import yaml

from data.split_locations import group_summary, location_stats, propose, write_split_plan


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
