import logging
from unittest.mock import Mock, call

import pytest

from tracking import rundir, session


def test_execution_log_excludes_libreyolo_and_detaches_after_failure(tmp_path):
    logger = logging.getLogger("vision_lab.test")
    with pytest.raises(RuntimeError, match="stop"), session.execution_log(tmp_path):
        logger.warning("inside-run")
        logging.getLogger("libreyolo.training").warning("trainer-only")
        raise RuntimeError("stop")

    logger.warning("outside-run")
    text = (tmp_path / "execution.log").read_text()
    assert "inside-run" in text
    assert "trainer-only" not in text
    assert "outside-run" not in text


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
    execution = session.new_execution()
    assert execution["status"] == "running"
    assert execution["ended_at"] is None

    session.finish_execution(execution, "training", error)

    assert execution["status"] == status
    assert execution["failed_stage"] == stage
    assert execution["error"] == message
    assert execution["ended_at"]


def test_add_resume_refuses_extension_keys_that_replace_the_attempt_fields():
    record = {"resumes": []}
    attempt = session.add_resume(
        record, checkpoint="weights/last.pt", sha256="abc", extension={"config_changes": {}}
    )
    assert attempt["config_changes"] == {}
    with pytest.raises(ValueError, match="checkpoint, number"):
        session.add_resume(
            record,
            checkpoint="weights/last.pt",
            sha256="abc",
            extension={"number": 9, "checkpoint": None},
        )
    assert len(record["resumes"]) == 1


def test_interrupted_resume_marks_only_the_current_attempt_and_closes_loggers(tmp_path):
    record = session.new_training_record(tmp_path, tmp_path.parent, task="detect")
    session.finish_execution(record["execution"], "finalize")
    original = record["execution"].copy()
    attempt = session.add_resume(record, checkpoint="weights/last.pt", sha256="abc")
    backend = Mock()

    with (
        pytest.raises(KeyboardInterrupt),
        session.training_attempt(tmp_path, record, attempt) as progress,
    ):
        progress.attach_loggers([backend])
        progress.stage = "training"
        raise KeyboardInterrupt("stop")

    saved = rundir.read_record(tmp_path)
    assert saved["run_id"] == record["run_id"]
    assert saved["execution"] == original
    resume = saved["resumes"][0]
    assert resume["number"] == 1
    assert resume["checkpoint"] == {"path": "weights/last.pt", "sha256": "abc"}
    assert resume["execution"]["status"] == "interrupted"
    assert resume["execution"]["failed_stage"] == "training"
    assert backend.method_calls == [call.mark_failed("interrupted"), call.close()]


def test_evaluation_retry_clears_failure_and_keeps_prediction_id(tmp_path):
    record = {
        "id": "prediction-id",
        "status": "predicted",
        "predictions_sha256": "abc",
        "split": "val",
        "model_id": "yolo9-s",
    }
    config = {"tracking": {"kind": "none"}}
    session.start_evaluation(tmp_path, record, config)
    assert rundir.read_record(tmp_path)["status"] == "evaluating"
    session.finish_run(tmp_path, record, error=ValueError("invalid prediction"))
    failed = rundir.read_record(tmp_path)
    assert failed["status"] == "failed"
    assert failed["finished"]
    assert failed["error"] == "ValueError: invalid prediction"

    session.start_evaluation(tmp_path, record, config)
    restarted = rundir.read_record(tmp_path)
    assert restarted["status"] == "evaluating"
    assert restarted["finished"] is None
    assert restarted["error"] is None
    session.finish_run(tmp_path, record)
    completed = rundir.read_record(tmp_path)
    assert completed["id"] == "prediction-id"
    assert completed["predictions_sha256"] == "abc"
    assert completed["status"] == "completed"
    assert completed["finished"]
    assert completed["error"] is None
