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


def test_load_config_requires_a_mapping(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("batch: 8\n", encoding="utf-8")
    assert resume.load_config(path) == {"batch": 8}

    path.write_text("- batch\n", encoding="utf-8")
    with pytest.raises(TypeError, match="매핑"):
        resume.load_config(path)


def test_warn_on_changed_config_ignores_location_keys(tmp_path, caplog):
    (tmp_path / "train_config.initial.yaml").write_text(
        "batch: 8\nname: run-001\nresume: false\n", encoding="utf-8"
    )
    (tmp_path / "train_config.yaml").write_text(
        "batch: 16\nname: run-001\nresume: weights/last.pt\n", encoding="utf-8"
    )

    with caplog.at_level("WARNING"):
        resume.warn_on_changed_config(tmp_path)

    assert "재개 후 달라진 학습 설정: batch" in caplog.text
    assert "resume" not in caplog.text.split("설정:")[1]


def test_warn_on_changed_config_reports_missing_files(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        resume.warn_on_changed_config(tmp_path)

    assert "재개 설정을 비교할 수 없습니다" in caplog.text
