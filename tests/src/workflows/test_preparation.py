from unittest.mock import Mock

import pytest
import yaml

from data import child_frames, raw_manifest
from workflows.preparation import (
    InvalidPreparationOptions,
    build_raw_manifests,
    extract_child_frames,
    resize_dataset,
)


def test_manifest_selection_is_validated_before_writing(tmp_path, monkeypatch):
    options = {
        "raw_dir": tmp_path / "raw",
        "output_dir": tmp_path / "manifests",
        "known_datasets": ["095", "101"],
        "fields": ["file_name", "match_status"],
        "image_suffixes": [".jpg"],
        "time_of_day": {},
    }
    for code in options["known_datasets"]:
        (options["raw_dir"] / f"{code}.sample").mkdir(parents=True)
    rows = Mock(return_value=[{"file_name": "sample.jpg", "match_status": "matched"}])
    monkeypatch.setattr(raw_manifest, "manifest_rows", rows)

    with pytest.raises(InvalidPreparationOptions, match="999"):
        build_raw_manifests(dataset=[101, 999], **options)
    assert not options["output_dir"].exists()

    result = build_raw_manifests(dataset=[101, 95, "095", "101"], **options)
    assert list(result) == ["101", "095"]
    assert rows.call_count == 2
    for code in result:
        path = options["output_dir"] / code / "manifest.csv"
        assert path.read_text().splitlines() == ["file_name,match_status", "sample.jpg,matched"]


def test_extract_child_frames_uses_reviewed_plan(tmp_path, monkeypatch):
    plan = tmp_path / "splits.yaml"
    manifest = tmp_path / "110.csv"
    child = {
        "source_manifest": str(manifest),
        "dataset_folder": "110.sample",
        "frames_folder": "frames",
        "frames_per_video": 38,
    }
    plan.write_text(yaml.safe_dump({"child_zone": child}))
    extract = Mock(return_value=76)
    monkeypatch.setattr(child_frames, "extract_frames", extract)

    destination, count = extract_child_frames(plan, tmp_path / "raw", tmp_path / "processed")

    assert destination == tmp_path / "processed/frames"
    assert count == 76
    extract.assert_called_once_with(manifest, tmp_path / "raw/110.sample", destination, 38)


def test_resize_checks_existing_training_config_before_processing(tmp_path):
    config = tmp_path / "small.yaml"
    config.write_text("name: keep")
    with pytest.raises(FileExistsError, match="small.yaml"):
        resize_dataset(
            source="original",
            name="small",
            output_dir=tmp_path,
            config_dir=tmp_path,
            max_side=640,
            quality=95,
            workers=1,
        )
    assert config.read_text() == "name: keep"
    assert not (tmp_path / "small").exists()
