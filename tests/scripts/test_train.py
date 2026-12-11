import os
import signal
from importlib import import_module
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def train_script(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return import_module("train")


@pytest.fixture
def config(tmp_path):
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"initial weights")
    return {
        "task": "detect",
        "project": str(tmp_path / "runs"),
        "name": "baseline",
        "data": "mini",
        "data_config_dir": str(tmp_path / "data-config"),
        "raw_dir": str(tmp_path / "raw"),
        "model": {"id": "yolox-s", "weights": str(weights)},
        "tracking": {"kind": "none"},
        "purpose": "smoke",
        "seed": 13,
        "train": {"epochs": 1, "batch": 8},
    }


def test_sigterm_becomes_keyboard_interrupt(train_script):
    previous = signal.getsignal(signal.SIGTERM)
    try:
        train_script.interrupt_on_sigterm()
        with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
            os.kill(os.getpid(), signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_build_train_call_uses_saved_values(train_script, config):
    weights, data_yaml, options = train_script.build_train_call(config)

    assert weights == Path(config["model"]["weights"])
    assert data_yaml == Path(config["data_config_dir"]) / "mini.yaml"
    assert options == {"epochs": 1, "batch": 8, "seed": 13}


def test_new_training_records_the_claimed_folder_and_mlflow_id(
    train_script, config, tmp_path, monkeypatch
):
    config["tracking"] = {"kind": "mlflow", "uri": "http://mlflow:5000"}
    root = Path(config["project"])
    run_dir = root / "baseline_2"
    (root / "baseline").mkdir(parents=True)
    source_dir = root / "previous"
    source_weights = source_dir / "weights" / "last.pt"
    source_weights.parent.mkdir(parents=True)
    Path(config["model"]["weights"]).replace(source_weights)
    config["model"]["weights"] = str(source_weights)
    train_script.rundir.write_record(source_dir, {"run_id": "source-id"})
    calls = []

    class FakeLogger:
        def __init__(self, on_run_start):
            self.on_run_start = on_run_start

        def close(self):
            calls.append("closed")

    def make_loggers(**kwargs):
        assert kwargs["run_name"] == "baseline_2"
        assert kwargs["tags"]["run_dir"] == "runs/baseline_2"
        return [FakeLogger(kwargs["on_run_start"])]

    def train(weights, data_yaml, options, loggers, *, on_start, model_class, size):
        assert model_class is None
        assert options["project"] == str(root)
        assert options["name"] == "baseline_2"
        assert options["exist_ok"] is True
        assert train_script.rundir.read_record(run_dir)["execution"]["status"] == "running"
        assert yaml.safe_load((run_dir / "config.yaml").read_text())["name"] == "baseline"
        (run_dir / "train_config.yaml").write_text("batch: 8\n")
        on_start(1)
        loggers[0].on_run_start("tracking-id")
        assert train_script.rundir.read_record(run_dir)["mlflow_run_id"] == "tracking-id"
        return {"save_dir": str(run_dir)}

    monkeypatch.setattr(train_script.tracking, "check_server", calls.append)
    monkeypatch.setattr(train_script.tracking, "make_loggers", make_loggers)
    monkeypatch.setattr(train_script.checks, "check_dataset", lambda *args: tmp_path)
    monkeypatch.setattr(train_script.runner, "train", train)

    train_script.run_new(
        config, ["name=baseline"], tmp_path, sweep_id="sweep-test", hydra_job_num=1
    )

    record = train_script.rundir.read_record(run_dir)
    assert record["execution"]["status"] == "completed"
    assert record["execution"]["ended_at"]
    assert record["sweep_id"] == "sweep-test"
    assert record["hydra_job_num"] == 1
    assert record["provenance"]["weights"]["sha256"]
    assert record["source_run_id"] == "source-id"
    assert (run_dir / "train_config.initial.yaml").read_text() == "batch: 8\n"
    assert yaml.safe_load((run_dir / "overrides.yaml").read_text()) == ["name=baseline"]
    assert calls == ["http://mlflow:5000", "closed"]


def test_data_check_failure_preserves_log_and_execution_record(
    train_script, config, tmp_path, monkeypatch
):
    def check_dataset(data_yaml, raw_dir):
        raise FileNotFoundError("데이터셋 YAML이 없습니다.")

    monkeypatch.setattr(train_script.checks, "check_dataset", check_dataset)

    with pytest.raises(FileNotFoundError, match="데이터셋 YAML"):
        train_script.run_new(config, ["data=mini"], tmp_path)

    run_dir = Path(config["project"]) / "baseline"
    record = train_script.rundir.read_record(run_dir)
    assert record["execution"]["status"] == "failed"
    assert record["execution"]["failed_stage"] == "data_check"
    assert record["execution"]["ended_at"]
    assert record["mlflow_run_id"] is None
    assert record["sweep_id"] is None
    assert record["hydra_job_num"] is None
    assert "FileNotFoundError" in (run_dir / "execution.log").read_text()
    assert (run_dir / "config.yaml").is_file()
    with train_script.rundir.lock(run_dir):
        assert run_dir.is_dir()


def test_failure_before_data_check_is_recorded_as_setup(
    train_script, config, tmp_path, monkeypatch
):
    def attach(path):
        raise OSError("로그 파일을 열 수 없습니다.")

    monkeypatch.setattr(train_script.runlog, "attach", attach)

    with pytest.raises(OSError, match="로그 파일"):
        train_script.run_new(config, [], tmp_path)

    record = train_script.rundir.read_record(Path(config["project"]) / "baseline")
    assert record["execution"]["status"] == "failed"
    assert record["execution"]["failed_stage"] == "setup"


def test_mlflow_unavailable_does_not_consume_an_output_name(
    train_script, config, tmp_path, monkeypatch, caplog
):
    config["tracking"] = {"kind": "mlflow", "uri": "http://mlflow:5000"}

    def check_server(uri):
        raise ConnectionError("서버를 확인할 수 없습니다.")

    monkeypatch.setattr(train_script.tracking, "check_server", check_server)
    with pytest.raises(ConnectionError):
        train_script.run_new(config, [], tmp_path)

    assert not Path(config["project"]).exists()
    assert "docker compose up -d mlflow" in caplog.text
    assert "tracking=none" in caplog.text


@pytest.fixture
def saved_run(train_script, config, tmp_path, request):
    config["tracking"] = {"kind": "mlflow", "uri": "http://mlflow:5000"}
    run_dir = Path(config["project"]) / getattr(request, "param", "baseline_2")
    if run_dir.name == "yolox-s_aihub101-ped-v2":
        config.update(name=run_dir.name, data="aihub101-ped-v2")
        config["tracking"]["experiment"] = "ped/aihub101/phase1"
    checkpoint = run_dir / "weights" / "last.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint at epoch 1")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run_dir / "train_config.yaml").write_text("batch: 8\n", encoding="utf-8")
    train_script.rundir.write_record(
        run_dir,
        {
            "schema_version": 1,
            "run_id": "original-id",
            "run_name": run_dir.name,
            "run_dir": str(run_dir.relative_to(tmp_path)),
            "mlflow_run_id": "tracking-id",
            "provenance": {"libreyolo_version": train_script.provenance.libreyolo_version()},
            "execution": {"status": "interrupted"},
            "resumes": [],
        },
    )
    return run_dir


@pytest.mark.parametrize(
    "saved_run", ["baseline_2", "detect/yolox-s_aihub101-ped-v2"], indirect=True
)
def test_resume_uses_saved_batch_exact_folder_and_same_run(
    train_script, saved_run, tmp_path, monkeypatch
):
    calls = []

    def make_loggers(**kwargs):
        assert kwargs["resume_run_id"] == "tracking-id"
        assert kwargs["run_name"] == saved_run.name
        return []

    def train(weights, data_yaml, options, loggers, *, on_start, model_class, size):
        assert model_class is None
        assert weights == saved_run / "weights" / "last.pt"
        assert options["resume"] == str(weights)
        assert options["project"] == str(saved_run.parent)
        assert options["name"] == saved_run.name
        assert options["batch"] == 8
        assert options["exist_ok"]
        assert (saved_run / "train_config.initial.yaml").read_text() == "batch: 8\n"
        on_start(2)
        return {"save_dir": str(saved_run)}

    monkeypatch.setattr(train_script.tracking, "check_run", lambda *args: calls.append(args))
    monkeypatch.setattr(train_script.tracking, "make_loggers", make_loggers)
    monkeypatch.setattr(train_script.checks, "check_dataset", lambda *args: tmp_path)
    monkeypatch.setattr(train_script.runner, "train", train)
    before = (saved_run / "config.yaml").read_bytes()

    folder = str(saved_run.relative_to(tmp_path))
    train_script.run_resume(folder, [f"resume={folder}"], tmp_path)

    assert (saved_run / "config.yaml").read_bytes() == before
    record = train_script.rundir.read_record(saved_run)
    assert record["run_id"] == "original-id"
    assert record["mlflow_run_id"] == "tracking-id"
    assert record["execution"]["status"] == "interrupted"
    assert record["resumes"][0]["start_epoch"] == 2
    assert record["resumes"][0]["execution"]["status"] == "completed"
    assert calls == [("http://mlflow:5000", "tracking-id")]


def test_resume_refuses_unavailable_mlflow_without_changing_saved_run(
    train_script, saved_run, tmp_path, monkeypatch, caplog
):
    def check_run(*args):
        raise ConnectionError("MLflow 서버를 확인할 수 없습니다.")

    monkeypatch.setattr(train_script.tracking, "check_run", check_run)
    record_path = saved_run / "run.json"
    before = record_path.read_bytes()
    checkpoint = saved_run / "weights" / "last.pt"
    weights = checkpoint.read_bytes()

    with pytest.raises(ConnectionError, match="서버"):
        train_script.run_resume("runs/baseline_2", ["resume=runs/baseline_2"], tmp_path)

    assert record_path.read_bytes() == before
    assert checkpoint.read_bytes() == weights
    assert not (saved_run / "train_config.initial.yaml").exists()
    assert "처음부터 새 학습" in caplog.text
    assert "model.weights=runs/baseline_2/weights/last.pt" in caplog.text


def test_resume_rejects_a_renamed_folder(train_script, saved_run, tmp_path):
    moved_run = saved_run.rename(saved_run.with_name("moved"))
    record_path = moved_run / "run.json"
    before = record_path.read_bytes()
    with pytest.raises(ValueError, match="저장된 경로"):
        train_script.run_resume("runs/moved", ["resume=runs/moved"], tmp_path)

    assert record_path.read_bytes() == before
    assert not (moved_run / "execution.log").exists()


def test_resume_records_trainer_failure_and_uses_local_tracking_without_run_id(
    train_script, saved_run, tmp_path, monkeypatch
):
    record = train_script.rundir.read_record(saved_run)
    record["mlflow_run_id"] = None
    train_script.rundir.write_record(saved_run, record)

    def make_loggers(**kwargs):
        assert kwargs["kind"] == "none"
        return []

    def broken_checkpoint(*args, **kwargs):
        raise RuntimeError("체크포인트 손상")

    monkeypatch.setattr(train_script.tracking, "make_loggers", make_loggers)
    monkeypatch.setattr(train_script.checks, "check_dataset", lambda *args: tmp_path)
    monkeypatch.setattr(train_script.runner, "train", broken_checkpoint)

    with pytest.raises(RuntimeError, match="체크포인트 손상"):
        train_script.run_resume("runs/baseline_2", ["resume=runs/baseline_2"], tmp_path)

    attempt = train_script.rundir.read_record(saved_run)["resumes"][0]
    assert attempt["execution"]["status"] == "failed"
    assert attempt["execution"]["failed_stage"] == "trainer_init"
    assert attempt["start_epoch"] is None


def test_new_training_without_name_records_distinct_run_ids(
    train_script, config, tmp_path, monkeypatch
):
    config["name"] = None
    monkeypatch.setattr(train_script.checks, "check_dataset", lambda *args: tmp_path)
    monkeypatch.setattr(train_script.runner, "train", lambda *args, **kwargs: {})
    run_ids = set()
    for name in ["run-001", "run-002", "run-003"]:
        train_script.run_new(config, [], tmp_path)
        record = train_script.rundir.read_record(Path(config["project"]) / name)
        assert record["run_name"] == name
        run_ids.add(record["run_id"])
    assert len(run_ids) == 3


def test_model_class_transfers_weights_only_for_a_new_run(
    train_script, config, tmp_path, monkeypatch
):
    config["model"].update(id="yolo9_p2-s", model_class="LibreYOLO9P2", size="s")
    config["tracking"] = {"kind": "none"}
    calls = []

    def train(weights, data_yaml, options, loggers, *, on_start, model_class, size):
        calls.append((weights, options["resume"], model_class, size))
        return {}

    monkeypatch.setattr(train_script.checks, "check_dataset", lambda *args: tmp_path)
    monkeypatch.setattr(train_script.runner, "train", train)
    train_script.run_new(config, [], tmp_path)

    run_dir = Path(config["project"]) / "baseline"
    assert calls == [(Path(config["model"]["weights"]), False, "LibreYOLO9P2", "s")]
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert saved["model"]["model_class"] == "LibreYOLO9P2"

    checkpoint = run_dir / "weights" / "last.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"p2 checkpoint")
    folder = str(run_dir.relative_to(tmp_path))
    train_script.run_resume(folder, [f"resume={folder}"], tmp_path)

    assert calls[1] == (checkpoint, str(checkpoint), None, "s")
