import csv
import json
import subprocess
import sys
from collections import Counter

import yaml


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def cli(script, *overrides):
    subprocess.run([sys.executable, f"scripts/data/{script}.py", *overrides], check=True)


def test_propose_and_build_combined_dataset(tmp_path):
    raw = tmp_path / "raw"
    cctv, zone = raw / "101.sample", raw / "110.sample"
    cctv.mkdir(parents=True)
    zone.mkdir()
    manifest101, manifest110 = tmp_path / "101.csv", tmp_path / "110.csv"
    cctv_rows, annotations = [], []
    for place in range(6):
        for frame in range(4):
            image = len(cctv_rows) + 1
            camera = "AY" if place == 0 else "BC"
            cctv_rows.append(
                {
                    "match_status": "matched",
                    "location": str(place),
                    "camera": camera,
                    "height": 50,
                    "width": 100,
                    "file_name": f"{image}.jpg",
                    "num_persons": int(frame == 0),
                    "label_file": "one.json",
                    "label_image_id": image,
                }
            )
            annotations.append(
                {
                    "image_id": image,
                    "category_id": [7 if frame == 0 else 2],
                    "bbox": [[0, 0, 30, 50]],
                }
            )
    write_rows(manifest101, cctv_rows)
    (cctv / "one.json").write_text(json.dumps({"annotations": annotations}))
    zone_rows = []
    for minute in range(6):
        for camera in ("A", "b"):
            video_id = f"2020_10_22_16_{minute:02}_walk_{camera}"
            for n in range(1, 5):
                zone_rows.append(
                    {
                        "video_id": video_id,
                        "match_status": "matched",
                        "height": 50,
                        "width": 100,
                        "num_persons": int(n == 1),
                        "file_name": f"{video_id}/f_{n}.jpg",
                        "label_file": "positive.xml" if n == 1 else "background.xml",
                    }
                )
    write_rows(manifest110, zone_rows)
    (zone / "positive.xml").write_text("""
        <annotation><object><name>person</name><bndbox><xmin>-5</xmin><ymin>10</ymin>
        <xmax>30</xmax><ymax>70</ymax></bndbox></object>
        <object><name>person</name><bndbox><xmin>100</xmin><ymin>10</ymin>
        <xmax>130</xmax><ymax>20</ymax></bndbox></object></annotation>""")
    (zone / "background.xml").write_text("<annotation/>")

    # Hydra가 생성한 분할 안을 실제 build_coco 진입점에서도 읽도록 한다.
    config_root = tmp_path / "config"
    plan_file = config_root / "splits" / "mixed.splits.yaml"
    cli(
        "propose_splits",
        "sources=detect-person-all",
        f"manifest={manifest101}",
        f"child_zone.source_manifest={manifest110}",
        "child_zone.dataset_folder=110.sample",
        "child_zone.frames_per_video=2",
        "min_locations=1",
        "min_person_images=1",
        "required_kinds=[BC]",
        "required_heights=[50]",
        "trials=5",
        f"output={plan_file}",
    )
    plan = yaml.safe_load(plan_file.read_text())
    assert "0" in plan["splits"]["train"]  # AY 장소는 학습에 둔다.
    groups = plan["child_zone"]["splits"]
    assert sorted(g for names in groups.values() for g in names) == [
        f"2020_10_22_16_{minute:02}" for minute in range(6)
    ]
    for split, names in groups.items():
        assert plan["child_zone"]["summary"][split]["person_images"] == 2 * len(names)
        assert plan["child_zone"]["summary"][split]["images"] == 4 * len(names)

    out = tmp_path / "processed"
    dataset = out / "mixed"
    cli(
        "build_coco",
        f"hydra.searchpath=[file://{config_root}]",
        "splits@split_plan=mixed.splits",
        "name=mixed",
        "dataset_folder=101.sample",
        f"manifest={manifest101}",
        f"raw_dir={raw}",
        f"output_dir={out}",
        f"config_dir={config_root}",
        "background_ratio=0.6",
    )
    meta = yaml.safe_load((dataset / "metadata.yaml").read_text())
    assert meta["splits_file"] == str(plan_file)
    assert meta["dataset_folder"] == ["101.sample", "110.sample"]
    assert meta["frames_per_video"] == 2
    assert meta["source_issues"]["110"] == {"empty_box": 12}
    with (dataset / "manifest.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for split in groups:
        for source in ("101", "110"):
            selected = [r for r in rows if r["source"] == source and r["split"] == split]
            assert all(r["file_name"].startswith(f"{source}.sample/") for r in selected)
            if source == "110":
                assert all(r["video_id"][:16] in groups[split] for r in selected)
            counts = Counter(bool(int(r["num_persons"])) for r in selected)
            summary = meta["source_summary"][source][split]
            assert summary["person_images"] == counts[True]
            assert summary["background_images"] == counts[False]
            assert summary["background_shortfall"] == (
                round(counts[True] * 0.6 / 0.4) - counts[False]
            )
            if source == "110":
                assert summary["background_shortfall"] > 0
            else:
                assert summary["background_shortfall"] == 0
    directory = dataset / "annotations"
    test = json.loads((directory / "test.json").read_text())
    for source in ("101", "110"):
        subset = json.loads((directory / f"test-{source}.json").read_text())
        expected = [im for im in test["images"] if im["file_name"].startswith(f"{source}.sample/")]
        assert expected and subset["images"] == expected
        ids = {im["id"] for im in expected}
        assert subset["annotations"] == [a for a in test["annotations"] if a["image_id"] in ids]
        assert subset["categories"] == [{"id": 1, "name": "person"}]
        if source == "110":
            assert all(a["bbox"] == [0, 10, 30, 40] for a in subset["annotations"])
    config = yaml.safe_load((config_root / "mixed.yaml").read_text())
    assert config["path"] == str(dataset)
    assert config["annotations"]["test"] == "annotations/test.json"

    # 101의 수동 배정도 보존하는지 확인한다.
    plan["splits"]["train"].reverse()
    plan_file.write_text(yaml.safe_dump(plan))
    cli("propose_splits", "sources=detect-person-all", "reuse_locations=true",
        f"manifest={manifest101}", f"child_zone.source_manifest={manifest110}",
        "child_zone.frames_per_video=3", f"output={plan_file}")
    updated = yaml.safe_load(plan_file.read_text())
    assert updated.pop("child_zone")["frames_per_video"] == 3
    del plan["child_zone"]
    assert updated == plan
