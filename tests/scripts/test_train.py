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
    run_dir = root / "baseline-v2"
    (root / "baseline").mkdir(parents=True)
    calls = []

    class FakeLogger:
        def __init__(self, on_run_start):
            self.on_run_start = on_run_start

        def close(self):
            calls.append("closed")

    def make_loggers(**kwargs):
        assert kwargs["run_name"] == "baseline-v2"
        assert kwargs["tags"]["run_dir"] == "runs/baseline-v2"
        return [FakeLogger(kwargs["on_run_start"])]

    def train(weights, data_yaml, options, loggers, *, on_start):
        assert options["project"] == str(root)
        assert options["name"] == "baseline-v2"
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

    train_script.run_new(config, ["name=baseline"], tmp_path)

    record = train_script.rundir.read_record(run_dir)
    assert record["execution"]["status"] == "completed"
    assert record["execution"]["ended_at"]
    assert record["provenance"]["weights"]["sha256"]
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
    assert "FileNotFoundError" in (run_dir / "execution.log").read_text()
    assert (run_dir / "config.yaml").is_file()
    with train_script.rundir.lock(run_dir):
        assert run_dir.is_dir()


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
