"""ADR-0009 Taxonomy, Run·LoggedModel 명명, Registry Alias, Config Diff 단위 테스트."""

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from tracking.config_diff import (
    compute_config_diff,
    diff_tags,
    differing_keys,
    flatten_config,
    write_config_diff,
)
from tracking.layout import allocate, experiment_name, format_run_name, model_tags
from tracking.schema import (
    ALLOWED_CHANGE_TARGETS,
    format_logged_model_name,
    registry_alias_for_role,
    shorten_dataset_name,
    validate_change_target,
    validate_secondary_targets,
)


def test_change_target_validation_accepts_nine_axes_and_rejects_legacy():
    assert len(ALLOWED_CHANGE_TARGETS) == 9
    for target in ALLOWED_CHANGE_TARGETS:
        assert validate_change_target(target) == target

    for invalid in ("model", "data", "training", "unknown"):
        with pytest.raises(ValueError, match="change.target"):
            validate_change_target(invalid)


def test_secondary_targets_normalization():
    assert validate_secondary_targets(None) == "none"
    assert validate_secondary_targets("none") == "none"
    assert validate_secondary_targets("preprocessing, augmentation") == "preprocessing,augmentation"
    assert validate_secondary_targets(["dataset", "hyperparameter"]) == "dataset,hyperparameter"
    with pytest.raises(ValueError, match="change.target"):
        validate_secondary_targets("dataset,invalid_axis")


@pytest.mark.parametrize(
    ("kind", "objective", "expected"),
    [
        ("train", "baseline_train", "baseline"),
        ("train", "ablation", "ablation"),
        ("train", "tuning", "tuning"),
        ("train", "improvement", "improvement"),
        ("train", "repro_check", "repro-check"),
        ("eval", "baseline_eval", "baseline-eval"),
        ("eval", "final_test", "final-test"),
        ("compare", None, "compare"),
        ("infer", "baseline_eval", "infer"),
        ("smoke", "baseline_train", "smoke"),
    ],
)
def test_dataset_objective_groups(kind, objective, expected):
    config = {"tracking": {"experiment_objective": objective}}
    assert experiment_name(config, kind, dataset="All_640") == f"all-640_{expected}"


def test_model_details_are_tags_and_do_not_split_groups():
    cfg = {"train": {"batch": 16, "epochs": 50, "lr0": 0.001}}
    first = experiment_name(cfg, "train", model="yolox-s", dataset="all-640")
    cfg["naming"] = {"backbone": "R50", "neck": "fpn", "variant": "with_cbam"}
    cfg["train"].update(batch=32, epochs=100, imgsz=960)
    assert experiment_name(cfg, "train", model="yolo9-s", dataset="all-640") == first
    assert first == "all-640_baseline"
    assert model_tags(cfg, "yolo9-s") == {
        "model.variant": "with-cbam", "model.backbone": "r50", "model.neck": "fpn",
    }
    assert model_tags({}, "yolo9_p2-s")["model.variant"] == "with-p2-head"
    for bad in ("___", "../unsafe", "a/b", "한글"):
        cfg["naming"]["variant"] = bad
        with pytest.raises(ValueError):
            model_tags(cfg, "yolo9-s")


def test_explicit_experiment_names_override_automatic_groups():
    cfg = {"tracking": {"experiment": "manual"}, "experiment_name": "preferred"}
    for kind in ("train", "eval", "compare"):
        assert experiment_name(cfg, kind, dataset="ds") == "preferred"
        assert experiment_name({"tracking": cfg["tracking"]}, kind, dataset="ds") == "manual"
    assert experiment_name({"purpose": "initial_baseline"}, "train", dataset="ds") == "ds_p2-init"
    assert experiment_name({}, "eval", dataset="ds") == "ds_baseline-eval"


def test_structured_run_names_and_logged_model_name():
    assert shorten_dataset_name("detect-person-all-640") == "all640"
    assert shorten_dataset_name("person-mini") == "mini"

    # MLflow 3.18.0 LoggedModel 이름 금지 문자(/ : . % " ') 제거 확인
    lm_name = format_logged_model_name("yolo9_p2-s", "run-003.best")
    assert lm_name == "yolo9_p2-s__run-003-best"
    assert not any(ch in lm_name for ch in ("/", ":", ".", "%", '"', "'"))


def test_run_time_seed_and_parallel_collision(tmp_path):
    start = datetime(2026, 11, 30, 8, 27, tzinfo=timezone.utc)
    assert format_run_name(start) == "2026-11-30-17-27-00-000000"
    with patch("tracking.layout.datetime") as clock:
        clock.now.return_value = start
        first, _ = allocate(tmp_path, "data_baseline", "train", seed=42)
        second, fields = allocate(tmp_path, "data_baseline", "train", seed=42)
    assert first.name == "2026-11-30-17-27-00-000000"
    assert second.name == "2026-11-30-17-27-00-000001"
    assert first.parent == second.parent == tmp_path
    assert fields["seed"] == 42
    assert (first / ".hydra").is_dir()
    assert experiment_name({"experiment_name": "P2 / baseline"}, "train", model="m", dataset="d") == "P2 / baseline"


def test_registry_alias_mapping():
    assert registry_alias_for_role("current_best", "yolo9_p2-s") == "champion"
    assert registry_alias_for_role("candidate", "dfine-s") == "challenger"
    assert registry_alias_for_role("initial_baseline", "yolo9-s") == "baseline-yolo9s"
    assert registry_alias_for_role("finetuned", "yolox-s") is None


def test_config_diff_changed_added_removed_and_ignored(tmp_path: Path):
    base = {
        "name": "tr-003",
        "data": "detect-person-all-640",
        "train": {"imgsz": 640, "epochs": 50, "old_flag": True},
        "tracking": {"uri": "http://mlflow:5000", "baseline_run_id": "none"},
    }
    curr = {
        "name": "tr-008",
        "data": "detect-person-all-960",
        "train": {"imgsz": 960, "epochs": 50, "copy_paste": 0.2},
        "tracking": {"uri": "http://other:5000", "baseline_run_id": "base-id"},
    }
    assert flatten_config({"a": {"b": 1}}) == {"a.b": 1}

    diff_doc = compute_config_diff(base, curr, baseline_run_id="base-id", baseline_run_name="tr-003")
    assert diff_doc["status"] == "ok"
    assert diff_doc["change_count"] == 4
    changed_keys = [item["key"] for item in diff_doc["changed"]]
    assert changed_keys == ["data", "train.imgsz"]
    assert diff_doc["added"] == [{"key": "train.copy_paste", "current": 0.2}]
    assert diff_doc["removed"] == [{"key": "train.old_flag", "baseline": True}]

    tags = diff_tags(diff_doc)
    assert tags["diff.has_changes"] == "true"
    assert tags["diff.count"] == "4"
    assert "train.imgsz:640->960" in tags["diff.summary"]
    assert "(+1)" in tags["diff.summary"]

    out_path = write_config_diff(tmp_path / "config_diff.json", diff_doc)
    assert out_path.is_file()

    no_base = compute_config_diff(None, curr)
    assert no_base["status"] == "no_baseline"
    assert diff_tags(no_base) == {"diff.has_changes": "false", "diff.count": "0", "diff.summary": "none"}


def test_differing_keys_distinguishes_missing_from_none_and_keeps_ignore_rules():
    before = {"seed": None, "name": "a", "train": {"batch": 2}}
    after = {"name": "b", "train": {"batch": 4}, "added": None}
    assert differing_keys(before, after, {"name"}) == ["added", "seed", "train"]
    diff = compute_config_diff(before, after)
    assert diff["changed"] == [{"key": "train.batch", "baseline": 2, "current": 4}]
    assert diff["added"] == [{"key": "added", "current": None}]
    assert diff["removed"] == [{"key": "seed", "baseline": None}]
