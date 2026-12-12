import logging
from pathlib import Path

import pytest

from tracking import rundir


def test_execution_log_excludes_libreyolo_and_detaches_after_failure(tmp_path):
    logger = logging.getLogger("vision_lab.test")
    with pytest.raises(RuntimeError, match="stop"), rundir.execution_log(tmp_path):
        logger.warning("inside-run")
        logging.getLogger("libreyolo.training").warning("trainer-only")
        raise RuntimeError("stop")

    logger.warning("outside-run")
    text = (tmp_path / "execution.log").read_text()
    assert "inside-run" in text
    assert "trainer-only" not in text
    assert "outside-run" not in text


def test_claim_allocates_numbered_directories(tmp_path):
    for expected in ["run-001", "run-002", "run-003"]:
        path = rundir.claim(tmp_path, None)
        assert path.name == expected
        assert path.is_dir()


@pytest.mark.parametrize(("last", "expected"), [("run-005", "run-006"), ("run-999", "run-1000")])
def test_claim_uses_largest_directory_number(tmp_path, last, expected):
    for name in ["run-001", last, "baseline_90", "yolox-s_aihub101-ped-v2"]:
        (tmp_path / name).mkdir()
    assert rundir.claim(tmp_path, None).name == expected


def test_claim_increments_custom_name(tmp_path):
    for expected in ["baseline", "baseline_2", "baseline_3"]:
        assert rundir.claim(tmp_path, "baseline").name == expected


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "/path", "a\\b"])
def test_claim_rejects_invalid_names(tmp_path, name):
    with pytest.raises(ValueError):
        rundir.claim(tmp_path, name)


def test_lock_rejects_second_holder_and_releases_after_error(tmp_path: Path):
    with pytest.raises(ValueError, match="failed"), rundir.lock(tmp_path):
        with pytest.raises(rundir.RunDirBusy), rundir.lock(tmp_path):
            pytest.fail("같은 폴더의 잠금을 두 번 확보했다.")
        raise ValueError("failed")

    with rundir.lock(tmp_path):
        assert tmp_path.is_dir()


def test_run_record_round_trip_and_failed_write_preserves_previous(tmp_path: Path):
    original = {"schema_version": 1, "execution": {"started_at": rundir.utc_now()}}
    rundir.write_record(tmp_path, original)
    assert rundir.read_record(tmp_path) == original

    with pytest.raises(TypeError):
        rundir.write_record(tmp_path, {"execution": object()})

    assert rundir.read_record(tmp_path) == original
    assert list(tmp_path.iterdir()) == [tmp_path / "run.json"]


@pytest.mark.parametrize(
    ("error", "status", "stage", "message"),
    [
        (None, "completed", None, None),
        (KeyboardInterrupt("SIGTERM"), "interrupted", "training", "KeyboardInterrupt: SIGTERM"),
        (ValueError("첫 줄\n둘째 줄"), "failed", "training", "ValueError: 첫 줄 둘째 줄"),
        (KeyboardInterrupt(), "interrupted", "training", "KeyboardInterrupt"),
    ],
)
def test_finish_execution_records_status(error, status, stage, message):
    execution = rundir.new_execution()
    assert execution["status"] == "running"
    assert execution["ended_at"] is None

    rundir.finish_execution(execution, "training", error)

    assert execution["status"] == status
    assert execution["failed_stage"] == stage
    assert execution["error"] == message
    assert execution["ended_at"]


def test_preserve_initial_config_keeps_the_first_copy(tmp_path):
    rundir.preserve_initial_config(tmp_path)
    assert not (tmp_path / "train_config.initial.yaml").exists()

    (tmp_path / "train_config.yaml").write_text("batch: 8\n", encoding="utf-8")
    rundir.preserve_initial_config(tmp_path)
    (tmp_path / "train_config.yaml").write_text("batch: 16\n", encoding="utf-8")
    rundir.preserve_initial_config(tmp_path)

    assert (tmp_path / "train_config.initial.yaml").read_text(encoding="utf-8") == "batch: 8\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "train_config.initial.yaml",
        "train_config.yaml",
    ]


def test_relative_path_is_relative_to_repo(tmp_path):
    assert rundir.relative_path(tmp_path / "outputs" / "run-001", tmp_path) == "outputs/run-001"


def test_claim_with_prefix_continues_after_legacy_run_numbers(tmp_path):
    (tmp_path / "run-007").mkdir()
    assert rundir.claim(tmp_path, None, prefix="tr").name == "tr-008"
    assert (
        rundir.claim(
            tmp_path,
            None,
            prefix="tr",
            name_builder=lambda seq: f"{seq}__yolo9_p2-s__architecture-p2_head__all640",
        ).name
        == "tr-009__yolo9_p2-s__architecture-p2_head__all640"
    )
    assert rundir.claim(tmp_path, None, prefix="tr").name == "tr-010"

    eval_root = tmp_path / "eval"
    eval_root.mkdir()
    (eval_root / "run-019").mkdir()
    assert rundir.claim(eval_root, None, prefix="ev").name == "ev-020"

    infer_root = tmp_path / "infer"
    assert rundir.claim(infer_root, None, prefix="inf").name == "inf-001"

    with pytest.raises(ValueError, match="접두사"):
        rundir.claim(tmp_path, None, prefix="TR_BAD")
