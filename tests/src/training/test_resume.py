from pathlib import Path

import pytest

from training import resume


def test_resume_disallows_other_overrides():
    resume.check_overrides(["resume=runs/baseline-v2"])
    with pytest.raises(ValueError, match="실행 폴더"):
        resume.check_overrides(["resume=runs/baseline-v2", "train.batch=16"])


def test_resume_checks_required_files(tmp_path: Path):
    (tmp_path / "run.json").touch()
    (tmp_path / "config.yaml").touch()
    (tmp_path / "weights").mkdir()
    with pytest.raises(FileNotFoundError, match="last.pt"):
        resume.check_files(tmp_path)

    (tmp_path / "weights" / "last.pt").touch()
    resume.check_files(tmp_path)


def test_resume_checks_location_and_version():
    record = {"run_dir": "runs/baseline", "provenance": {"libreyolo_version": "1.8.0"}}
    resume.check_location(record, "runs/baseline")
    resume.check_version(record, "1.8.0")

    with pytest.raises(ValueError, match="저장된 경로"):
        resume.check_location(record, "runs/baseline-v2")
    with pytest.raises(ValueError, match="버전"):
        resume.check_version(record, "1.9.0")


def test_diff_config_reports_changed_or_missing_training_values():
    initial = {"batch": 8, "seed": None, "project": "first"}
    current = {"batch": 16, "project": "second"}
    assert resume.diff_config(initial, current, {"project"}) == {
        "batch": (8, 16),
        "seed": (None, None),
    }
