from pathlib import Path

import pytest

from train import resume


def test_resume_disallows_other_overrides():
    assert resume.check_overrides(["resume=runs/baseline-v2"]) == {}
    with pytest.raises(ValueError, match="실행 폴더"):
        resume.check_overrides(["resume=runs/baseline-v2", "train.batch=16"])


def test_resume_accepts_only_extension_values():
    values = resume.check_overrides(
        ["train.epochs=100", "resume=runs/baseline", "train.patience=0"]
    )
    assert values == {"train.epochs": 100, "train.patience": 0}

    with pytest.raises(ValueError, match="한 번"):
        resume.check_overrides(["train.epochs=100"])
    with pytest.raises(ValueError, match="실행 폴더"):
        resume.check_overrides(["resume=a", "train.epochs=100", "train.epochs=120"])
    with pytest.raises(ValueError, match="정수"):
        resume.check_overrides(["resume=a", "train.epochs=1e2"])
    with pytest.raises(ValueError, match="0 이상"):
        resume.check_overrides(["resume=a", "train.patience=-1"])


def test_plan_changes_only_extends_epochs_and_skips_same_values():
    config = {"train": {"epochs": 50, "patience": 50}}
    assert resume.plan_changes(config, {"train.epochs": 100, "train.patience": 50}) == {
        "train.epochs": {"from": 50, "to": 100}
    }
    assert resume.plan_changes(config, {}) == {}
    for epochs in (50, 30):
        with pytest.raises(ValueError, match="저장된 값\\(50\\)보다 커야"):
            resume.plan_changes(config, {"train.epochs": epochs})


def test_archive_best_keeps_the_first_copy(tmp_path: Path):
    run_dir = tmp_path / "runs" / "run-002"
    (run_dir / "weights").mkdir(parents=True)
    assert resume.archive_best(run_dir, 50, tmp_path) is None

    best = run_dir / "weights" / "best.pt"
    best.write_bytes(b"best at epoch 40")
    archived = resume.archive_best(run_dir, 50, tmp_path)
    copy = run_dir / "weights" / "checkpoint" / "best_e50.pt"
    assert archived["path"] == "runs/run-002/weights/checkpoint/best_e50.pt"
    assert copy.read_bytes() == b"best at epoch 40"

    # 다시 늘려도 처음 보존한 사본은 덮지 않는다.
    best.write_bytes(b"best at epoch 90")
    assert resume.archive_best(run_dir, 50, tmp_path) == archived
    assert copy.read_bytes() == b"best at epoch 40"
    assert list(copy.parent.iterdir()) == [copy]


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


def test_warn_on_changed_config_skips_requested_extension(tmp_path, caplog):
    (tmp_path / "train_config.initial.yaml").write_text("epochs: 50\n", encoding="utf-8")
    (tmp_path / "train_config.yaml").write_text("epochs: 100\n", encoding="utf-8")

    with caplog.at_level("WARNING"):
        resume.warn_on_changed_config(tmp_path, frozenset({"epochs"}))

    assert "달라진 학습 설정" not in caplog.text


def test_warn_on_changed_config_reports_missing_files(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        resume.warn_on_changed_config(tmp_path)

    assert "재개 설정을 비교할 수 없습니다" in caplog.text
