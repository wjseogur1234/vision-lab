from pathlib import Path

import pytest
import yaml

from eval.plots import save_training_curves
from tracking import common, provenance, rundir, session
from tracking import train as train_tracking
from train import checks, pipeline, runner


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


@pytest.mark.parametrize("lr0", [0, -1, float("inf"), float("nan")])
def test_invalid_lr_is_rejected_before_allocating_a_run(config, tmp_path, lr0):
    config["train"]["lr0"] = lr0
    with pytest.raises(ValueError, match="학습률"):
        pipeline.run_new(config, [], tmp_path)
    assert not Path(config["project"]).exists()


def test_new_training_records_the_claimed_folder_and_mlflow_id(config, tmp_path, monkeypatch):
    config["purpose"] = "baseline"
    config["tracking"] = {"kind": "mlflow", "uri": "http://mlflow:5000"}
    root = Path(config["project"])
    experiment = "mini_baseline"
    run_dir = None
    source_dir = root / "previous"
    source_weights = source_dir / "weights" / "last.pt"
    source_weights.parent.mkdir(parents=True)
    Path(config["model"]["weights"]).replace(source_weights)
    config["model"]["weights"] = str(source_weights)
    rundir.write_record(source_dir, {"run_id": "source-id"})
    calls = []

    class FakeLogger:
        def __init__(self, on_run_start):
            self.on_run_start = on_run_start

        def upload_final_artifacts(self, run_id, folder):
            assert run_id == "tracking-id"
            assert rundir.read_record(folder)["execution"]["status"] == "completed"
            assert (folder / "artifacts/figures/val_ap_curve.png").is_file()
            calls.append("uploaded")

        def close(self):
            calls.append("closed")

    def make_loggers(**kwargs):
        nonlocal run_dir
        run_dir = tmp_path / kwargs["tags"]["run_dir"]
        assert run_dir.parent == root
        assert kwargs["run_name"] == f"{run_dir.name[:10]} yolox-s-{kwargs['tags']['run_id'][:8]}"
        assert kwargs["experiment"] == experiment
        return [FakeLogger(kwargs["on_run_start"])]

    def train(weights, data_yaml, options, loggers, *, on_start, model_class, size, baseline_path):
        assert model_class is None
        assert options["project"] == str(root)
        assert options["name"] == run_dir.name
        assert options["exist_ok"] is True
        assert rundir.read_record(run_dir)["execution"]["status"] == "running"
        assert yaml.safe_load((run_dir / ".hydra/config.yaml").read_text())["purpose"] == "baseline"
        (run_dir / "train_config.yaml").write_text("batch: 8\n")
        (run_dir / "metrics.jsonl").write_text(
            '{"epoch": 1, "validated": true, "train/loss": 0.4, "metrics/mAP50-95": 0.7}\n'
        )
        on_start(1)
        loggers[0].on_run_start("tracking-id")
        assert rundir.read_record(run_dir)["mlflow_run_id"] == "tracking-id"
        return {"save_dir": str(run_dir)}

    monkeypatch.setattr(common, "check_server", calls.append)
    monkeypatch.setattr(train_tracking, "make_loggers", make_loggers)
    monkeypatch.setattr(checks, "check_dataset", lambda *args: tmp_path)
    monkeypatch.setattr(runner, "train", train)

    pipeline.run_training(
        config, ["name=baseline"], tmp_path, sweep_id="sweep-test", hydra_job_num=1,
        save_curves=save_training_curves,
    )

    record = rundir.read_record(run_dir)
    assert record["execution"]["status"] == "completed"
    assert record["execution"]["ended_at"]
    assert (run_dir / "artifacts/figures/loss_curve.png").is_file()
    assert (run_dir / "artifacts/figures/val_ap_curve.png").is_file()
    assert record["sweep_id"] == "sweep-test"
    assert record["run_name"] == run_dir.name
    assert record["mlflow_run_name"] == f"{run_dir.name[:10]} yolox-s-{record['run_id'][:8]}"
    assert record["hydra_job_num"] == 1
    assert record["experiment_name"] == experiment
    assert record["variant"] == "baseline"
    assert record["provenance"]["weights"]["sha256"]
    assert record["source_run_id"] == "source-id"
    assert (run_dir / "train_config.initial.yaml").read_text() == "batch: 8\n"
    assert yaml.safe_load((run_dir / ".hydra/overrides.yaml").read_text()) == ["name=baseline"]
    assert calls == ["http://mlflow:5000", "uploaded", "closed"]


def test_data_check_failure_preserves_log_and_execution_record(config, tmp_path, monkeypatch):
    def check_dataset(data_yaml, raw_dir):
        raise FileNotFoundError("데이터셋 YAML이 없습니다.")

    monkeypatch.setattr(checks, "check_dataset", check_dataset)

    with pytest.raises(FileNotFoundError, match="데이터셋 YAML"):
        pipeline.run_new(config, ["data=mini"], tmp_path)

    run_dir = next(Path(config["project"]).glob("*/run.json")).parent
    record = rundir.read_record(run_dir)
    assert record["execution"]["status"] == "failed"
    assert record["execution"]["failed_stage"] == "data_check"
    assert record["execution"]["ended_at"]
    assert record["mlflow_run_id"] is None
    assert record["sweep_id"] is None
    assert record["hydra_job_num"] is None
    assert "FileNotFoundError" in (run_dir / "log.txt").read_text()
    assert (run_dir / ".hydra/config.yaml").is_file()
    with rundir.lock(run_dir):
        assert run_dir.is_dir()


def test_failure_before_data_check_is_recorded_as_setup(config, tmp_path, monkeypatch):
    def attach(path, **kwargs):
        raise OSError("로그 파일을 열 수 없습니다.")

    monkeypatch.setattr(session, "attach_file_handler", attach)

    with pytest.raises(OSError, match="로그 파일"):
        pipeline.run_new(config, [], tmp_path)

    record = rundir.read_record(next(Path(config["project"]).glob("*/run.json")).parent)
    assert record["execution"]["status"] == "failed"
    assert record["execution"]["failed_stage"] == "setup"


def test_mlflow_unavailable_does_not_consume_an_output_name(config, tmp_path, monkeypatch, caplog):
    config["purpose"] = "baseline"
    config["tracking"] = {"kind": "mlflow", "uri": "http://mlflow:5000"}

    def check_server(uri):
        raise ConnectionError("서버를 확인할 수 없습니다.")

    monkeypatch.setattr(common, "check_server", check_server)
    with pytest.raises(ConnectionError):
        pipeline.run_new(config, [], tmp_path)

    assert not Path(config["project"]).exists()
    assert "docker compose up -d mlflow" in caplog.text
    assert "tracking=none" in caplog.text


@pytest.fixture
def saved_run(config, tmp_path, request):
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
    rundir.write_record(
        run_dir,
        {
            "schema_version": 1,
            "run_id": "original-id",
            "run_name": run_dir.name,
            "run_dir": str(run_dir.relative_to(tmp_path)),
            "mlflow_run_id": "tracking-id",
            "provenance": {"libreyolo_version": provenance.libreyolo_version()},
            "execution": {"status": "interrupted"},
            "resumes": [],
        },
    )
    return run_dir


@pytest.mark.parametrize(
    "saved_run", ["baseline_2", "detect/yolox-s_aihub101-ped-v2"], indirect=True
)
@pytest.mark.parametrize("upload", [True, False])
def test_resume_uses_saved_batch_exact_folder_and_same_run(saved_run, tmp_path, monkeypatch, upload):
    calls = []

    def make_loggers(**kwargs):
        assert kwargs["resume_run_id"] == "tracking-id"
        assert kwargs["options"]["log_checkpoints"] is upload
        assert kwargs["run_name"] == saved_run.name
        return []

    def train(weights, data_yaml, options, loggers, *, on_start, model_class, size, baseline_path):
        assert model_class is None
        with pytest.raises(rundir.RunDirBusy), rundir.lock(saved_run):
            pytest.fail("재개 중에는 실행 폴더를 다시 잠글 수 없다.")
        assert weights == saved_run / "weights" / "last.pt"
        assert options["resume"] == str(weights)
        assert options["project"] == str(saved_run.parent)
        assert options["name"] == saved_run.name
        assert options["batch"] == 8
        assert options["exist_ok"]
        assert (saved_run / "train_config.initial.yaml").read_text() == "batch: 8\n"
        on_start(2)
        return {"save_dir": str(saved_run)}

    monkeypatch.setattr(common, "check_run", lambda *args: calls.append(args))
    monkeypatch.setattr(train_tracking, "make_loggers", make_loggers)
    monkeypatch.setattr(checks, "check_dataset", lambda *args: tmp_path)
    monkeypatch.setattr(runner, "train", train)
    config_path = saved_run / "config.yaml"
    saved = yaml.safe_load(config_path.read_text())
    saved["tracking"]["log_checkpoints"] = True
    config_path.write_text(yaml.safe_dump(saved))
    before = config_path.read_bytes()

    folder = str(saved_run.relative_to(tmp_path))
    request = {"resume": folder, "tracking": {"log_checkpoints": upload}}
    overrides = [f"resume={folder}"]
    if upload:
        overrides.append("tracking.log_checkpoints=true")
    pipeline.run_training(request, overrides, tmp_path)

    assert (saved_run / "config.yaml").read_bytes() == before
    record = rundir.read_record(saved_run)
    assert record["run_id"] == "original-id"
    assert record["mlflow_run_id"] == "tracking-id"
    assert record["execution"]["status"] == "interrupted"
    checkpoint = saved_run / "weights" / "last.pt"
    assert record["resumes"][0]["checkpoint"] == {
        "path": str(checkpoint.relative_to(tmp_path)),
        "sha256": provenance.file_sha256(checkpoint),
    }
    assert record["resumes"][0]["start_epoch"] == 2
    assert record["resumes"][0]["execution"]["status"] == "completed"
    assert calls == [("http://mlflow:5000", "tracking-id")]
    assert "config_changes" not in record["resumes"][0]


def _mark_finished(run_dir: Path) -> None:
    record = rundir.read_record(run_dir)
    record["execution"]["status"] = "completed"
    rundir.write_record(run_dir, record)


def test_extension_reads_frozen_last_and_leaves_best_separate(config, tmp_path, monkeypatch):
    config["train"]["epochs"] = 50

    def train(weights, data_yaml, options, loggers, *, on_start, **kwargs):
        run = Path(options["project"]) / options["name"]
        folder = run / "weights"
        (run / "train_config.yaml").write_text("batch: 8\n")
        if options["resume"]:
            assert options["resume"] == str(weights)
            assert weights == folder / "last-epoch-0050.pt"
            assert weights.read_bytes() == b"finished 50"
            on_start(51)
            (folder / "last.pt").write_bytes(b"finished 100")
            (folder / "best.pt").write_bytes(b"best 90")
        else:
            on_start(1)
            (folder / "last.pt").write_bytes(b"finished 50")
            (folder / "best.pt").write_bytes(b"best 40")
            (run / "metrics.jsonl").write_text('{"epoch": 50}\n')
        return {"save_dir": str(run)}

    monkeypatch.setattr(checks, "check_dataset", lambda *args: tmp_path)
    monkeypatch.setattr(runner, "train", train)
    run = Path(pipeline.run_new(config, [], tmp_path)["save_dir"])
    folder = run / "weights"
    path = run.relative_to(tmp_path).as_posix()
    pipeline.run_resume(path, [f"resume={path}", "train.epochs=100"], tmp_path)
    attempt = rundir.read_record(run)["resumes"][0]
    archived = folder / "last-epoch-0050.pt"
    assert attempt["checkpoint"] == attempt["provenance"]["weights"] == {
        "path": str(archived.relative_to(tmp_path)), "sha256": provenance.file_sha256(archived)
    }
    assert archived.read_bytes() == b"finished 50"
    assert (folder / "best-epoch-0050.pt").read_bytes() == b"best 40"
    assert (folder / "last.pt").read_bytes() == b"finished 100"
    assert (folder / "best.pt").read_bytes() == b"best 90"


def test_extended_resume_updates_epochs_and_keeps_previous_best(saved_run, tmp_path, monkeypatch):
    _mark_finished(saved_run)
    best = saved_run / "weights" / "best.pt"
    best.write_bytes(b"best before extension")
    seen = {}

    def make_loggers(**kwargs):
        seen["resume_tags"] = kwargs["resume_tags"]
        return []

    def train(weights, data_yaml, options, loggers, *, on_start, model_class, size, baseline_path):
        seen["epochs"], seen["patience"] = options["epochs"], options.get("patience")
        best.write_bytes(b"new best")
        on_start(1)
        return {"save_dir": str(saved_run)}

    monkeypatch.setattr(common, "check_run", lambda *args: None)
    monkeypatch.setattr(train_tracking, "make_loggers", make_loggers)
    monkeypatch.setattr(checks, "check_dataset", lambda *args: tmp_path)
    monkeypatch.setattr(runner, "train", train)

    folder = str(saved_run.relative_to(tmp_path))
    overrides = [f"resume={folder}", "train.epochs=3", "train.patience=0"]
    pipeline.run_training({"resume": folder}, overrides, tmp_path)

    assert seen == {
        "epochs": 3,
        "patience": 0,
        "resume_tags": {"resume.1.train.epochs": "1→3", "resume.1.train.patience": "None→0"},
    }
    saved = yaml.safe_load((saved_run / "config.yaml").read_text(encoding="utf-8"))
    assert saved["train"] == {"epochs": 3, "batch": 8, "patience": 0}
    attempt = rundir.read_record(saved_run)["resumes"][0]
    assert attempt["config_changes"] == {
        "train.epochs": {"from": 1, "to": 3},
        "train.patience": {"from": None, "to": 0},
    }
    archived = saved_run / "weights" / "checkpoint" / "best_e1.pt"
    assert attempt["archived_best"] == {
        "path": str(archived.relative_to(tmp_path)),
        "sha256": provenance.file_sha256(archived),
    }
    assert archived.read_bytes() == b"best before extension"
    assert attempt["execution"]["status"] == "completed"


def test_failed_extension_can_be_retried_with_the_same_epochs(
    saved_run, tmp_path, monkeypatch, caplog
):
    _mark_finished(saved_run)
    best = saved_run / "weights" / "best.pt"
    best.write_bytes(b"best of 1 epoch")
    tags = []

    def make_loggers(**kwargs):
        tags.append(kwargs["resume_tags"])
        return []

    def broken(*args, **kwargs):
        # 기록과 설정은 학습 전에 이미 바뀌어 있다.
        record = rundir.read_record(saved_run)
        assert record["resumes"][-1]["config_changes"] == {"train.epochs": {"from": 1, "to": 3}}
        assert yaml.safe_load((saved_run / "config.yaml").read_text())["train"]["epochs"] == 3
        raise RuntimeError("OOM")

    def train(weights, data_yaml, options, loggers, *, on_start, model_class, size, baseline_path):
        assert options["epochs"] == 3
        (saved_run / "train_config.yaml").write_text("batch: 8\nepochs: 3\n", encoding="utf-8")
        on_start(1)
        return {"save_dir": str(saved_run)}

    monkeypatch.setattr(common, "check_run", lambda *args: None)
    monkeypatch.setattr(train_tracking, "make_loggers", make_loggers)
    monkeypatch.setattr(checks, "check_dataset", lambda *args: tmp_path)
    folder = str(saved_run.relative_to(tmp_path))
    overrides = [f"resume={folder}", "train.epochs=3"]

    monkeypatch.setattr(runner, "train", broken)
    with pytest.raises(RuntimeError, match="OOM"):
        pipeline.run_resume(folder, overrides, tmp_path)
    best.write_bytes(b"partial best")

    monkeypatch.setattr(runner, "train", train)
    with caplog.at_level("WARNING"):
        pipeline.run_resume(folder, overrides, tmp_path)

    first, second = rundir.read_record(saved_run)["resumes"]
    assert first["execution"]["status"] == "failed"
    assert second["execution"]["status"] == "completed"
    assert second["config_changes"] == first["config_changes"]
    assert second["archived_best"] == first["archived_best"]
    archived = saved_run / "weights" / "checkpoint" / "best_e1.pt"
    assert archived.read_bytes() == b"best of 1 epoch"
    assert tags == [{"resume.1.train.epochs": "1→3"}, {"resume.2.train.epochs": "1→3"}]
    assert "달라진 학습 설정" not in caplog.text
    assert "반영되지 않았습니다" not in caplog.text


def test_extending_an_unfinished_run_does_not_archive_best(saved_run, tmp_path, monkeypatch):
    (saved_run / "weights" / "best.pt").write_bytes(b"best of an interrupted run")

    def train(weights, data_yaml, options, loggers, *, on_start, model_class, size, baseline_path):
        on_start(1)
        return {"save_dir": str(saved_run)}

    monkeypatch.setattr(common, "check_run", lambda *args: None)
    monkeypatch.setattr(train_tracking, "make_loggers", lambda **kwargs: [])
    monkeypatch.setattr(checks, "check_dataset", lambda *args: tmp_path)
    monkeypatch.setattr(runner, "train", train)
    folder = str(saved_run.relative_to(tmp_path))

    pipeline.run_resume(folder, [f"resume={folder}", "train.epochs=3"], tmp_path)

    attempt = rundir.read_record(saved_run)["resumes"][0]
    assert attempt["config_changes"] == {"train.epochs": {"from": 1, "to": 3}}
    assert attempt["archived_best"] is None
    assert not (saved_run / "weights" / "checkpoint").exists()


def test_later_resume_of_an_extended_run_does_not_warn_about_epochs(
    saved_run, tmp_path, monkeypatch, caplog
):
    (saved_run / "train_config.initial.yaml").write_text("batch: 8\nepochs: 1\n", encoding="utf-8")
    record = rundir.read_record(saved_run)
    record["resumes"].append(
        {
            "number": 1,
            "config_changes": {"train.epochs": {"from": 1, "to": 3}},
            "execution": {"status": "interrupted"},
        }
    )
    rundir.write_record(saved_run, record)

    def train(weights, data_yaml, options, loggers, *, on_start, model_class, size, baseline_path):
        (saved_run / "train_config.yaml").write_text(
            f"batch: {options['batch'] * 2}\nepochs: 3\n", encoding="utf-8"
        )
        on_start(2)
        return {"save_dir": str(saved_run)}

    monkeypatch.setattr(common, "check_run", lambda *args: None)
    monkeypatch.setattr(train_tracking, "make_loggers", lambda **kwargs: [])
    monkeypatch.setattr(checks, "check_dataset", lambda *args: tmp_path)
    monkeypatch.setattr(runner, "train", train)
    folder = str(saved_run.relative_to(tmp_path))

    with caplog.at_level("WARNING"):
        pipeline.run_resume(folder, [f"resume={folder}"], tmp_path)

    assert "재개 후 달라진 학습 설정: batch" in caplog.text
    assert "epochs" not in caplog.text
    # resume만 지정해도 끝나지 않은 연장을 잇는다.
    attempt = rundir.read_record(saved_run)["resumes"][-1]
    assert attempt["config_changes"] == {"train.epochs": {"from": 1, "to": 3}}
    saved = yaml.safe_load((saved_run / "config.yaml").read_text(encoding="utf-8"))
    assert saved["train"]["epochs"] == 3


def test_extended_resume_rejects_fewer_epochs_without_writing(saved_run, tmp_path, monkeypatch):
    monkeypatch.setattr(common, "check_run", lambda *args: None)
    (saved_run / "weights" / "best.pt").write_bytes(b"best")
    before = {path: path.read_bytes() for path in saved_run.rglob("*") if path.is_file()}
    folder = str(saved_run.relative_to(tmp_path))

    with pytest.raises(ValueError, match="커야"):
        pipeline.run_resume(folder, [f"resume={folder}", "train.epochs=1"], tmp_path)

    after = {path: path.read_bytes() for path in saved_run.rglob("*") if path.is_file()}
    assert after == before


def test_resume_refuses_unavailable_mlflow_without_changing_saved_run(
    saved_run, tmp_path, monkeypatch, caplog
):
    def check_run(*args):
        raise ConnectionError("MLflow 서버를 확인할 수 없습니다.")

    monkeypatch.setattr(common, "check_run", check_run)
    record_path = saved_run / "run.json"
    before = record_path.read_bytes()
    checkpoint = saved_run / "weights" / "last.pt"
    weights = checkpoint.read_bytes()

    with pytest.raises(ConnectionError, match="서버"):
        pipeline.run_resume("runs/baseline_2", ["resume=runs/baseline_2"], tmp_path)

    assert record_path.read_bytes() == before
    assert checkpoint.read_bytes() == weights
    assert not (saved_run / "train_config.initial.yaml").exists()
    assert "처음부터 새 학습" in caplog.text
    assert "model.weights=runs/baseline_2/weights/last.pt" in caplog.text


def test_resume_invalid_record_does_not_write_or_retain_lock(saved_run, tmp_path):
    record = rundir.read_record(saved_run)
    record["schema_version"] = 99
    rundir.write_record(saved_run, record)
    folder = str(saved_run.relative_to(tmp_path))
    with pytest.raises(ValueError, match="기록 형식"):
        pipeline.run_resume(folder, [f"resume={folder}"], tmp_path)

    with rundir.lock(saved_run):
        assert rundir.read_record(saved_run) == record
        assert not (saved_run / "train_config.initial.yaml").exists()


def test_resume_rejects_a_renamed_folder(saved_run, tmp_path):
    moved_run = saved_run.rename(saved_run.with_name("moved"))
    record_path = moved_run / "run.json"
    before = record_path.read_bytes()
    with pytest.raises(ValueError, match="저장된 경로"):
        pipeline.run_resume("runs/moved", ["resume=runs/moved"], tmp_path)

    assert record_path.read_bytes() == before
    assert not (moved_run / "execution.log").exists()


def test_resume_records_trainer_failure_and_uses_local_tracking_without_run_id(
    saved_run, tmp_path, monkeypatch
):
    record = rundir.read_record(saved_run)
    record["mlflow_run_id"] = None
    rundir.write_record(saved_run, record)

    def make_loggers(**kwargs):
        assert kwargs["kind"] == "none"
        return []

    def broken_checkpoint(*args, **kwargs):
        raise RuntimeError("체크포인트 손상")

    monkeypatch.setattr(train_tracking, "make_loggers", make_loggers)
    monkeypatch.setattr(checks, "check_dataset", lambda *args: tmp_path)
    monkeypatch.setattr(runner, "train", broken_checkpoint)

    with pytest.raises(RuntimeError, match="체크포인트 손상"):
        pipeline.run_resume("runs/baseline_2", ["resume=runs/baseline_2"], tmp_path)

    attempt = rundir.read_record(saved_run)["resumes"][0]
    assert attempt["execution"]["status"] == "failed"
    assert attempt["execution"]["failed_stage"] == "trainer_init"
    assert attempt["start_epoch"] is None


def test_local_training_ignores_extended_tracking_options(config, tmp_path, monkeypatch):
    config["tracking"] = {"kind": "none", "extended_tags": True}

    def train(weights, data_yaml, options, loggers, **kwargs):
        assert loggers == []
        return {}

    monkeypatch.setattr(checks, "check_dataset", lambda *args: tmp_path)
    monkeypatch.setattr(runner, "train", train)
    pipeline.run_new(config, [], tmp_path)

    run_dir = next(Path(config["project"]).glob("*/run.json")).parent
    assert rundir.read_record(run_dir)["execution"]["status"] == "completed"
    assert not (run_dir / "config_diff.json").exists()


def test_smoke_forbids_mlflow_tracking(config, tmp_path):
    config["purpose"] = "smoke"
    config["tracking"] = {"kind": "mlflow", "uri": "http://mlflow:5000"}
    with pytest.raises(ValueError, match="ADR-0009 1B"):
        pipeline.run_new(config, [], tmp_path)
    assert not Path(config["project"]).exists()


def test_new_training_without_name_records_distinct_run_ids(config, tmp_path, monkeypatch):
    config["name"] = None
    monkeypatch.setattr(checks, "check_dataset", lambda *args: tmp_path)
    monkeypatch.setattr(runner, "train", lambda *args, **kwargs: {})
    run_ids = set()
    root = Path(config["project"])
    for _ in range(3):
        pipeline.run_new(config, [], tmp_path)
    for folder in (p for p in root.iterdir() if p.is_dir()):
        record = rundir.read_record(folder)
        assert record["run_name"] == folder.name
        run_ids.add(record["run_id"])
    assert len(run_ids) == 3

    config["purpose"] = "baseline"
    pipeline.run_new(config, [], tmp_path)
    folder = next(p.parent for p in root.glob("*/run.json") if rundir.read_record(p.parent)["kind"] == "train")
    tr_record = rundir.read_record(folder)
    assert tr_record["run_name"] == folder.name
    assert tr_record["mlflow_run_name"] == folder.name


@pytest.mark.parametrize("purpose", ["baseline", "initial_baseline"])
def test_model_class_transfers_weights_only_for_a_new_run(config, tmp_path, monkeypatch, purpose):
    config["purpose"] = purpose
    config["model"].update(id="yolo9_p2-s", model_class="LibreYOLO9P2", size="s")
    config["tracking"] = {"kind": "none"}
    calls = []

    def train(weights, data_yaml, options, loggers, *, on_start, model_class, size, baseline_path):
        calls.append((weights, options["resume"], model_class, size))
        if model_class:
            baseline_path.parent.mkdir(parents=True, exist_ok=True)
            baseline_path.write_bytes(b"transferred model")
            on_start(1)
        else:
            assert baseline_path is None
            on_start(2)
        return {}

    monkeypatch.setattr(checks, "check_dataset", lambda *args: tmp_path)
    monkeypatch.setattr(runner, "train", train)
    pipeline.run_new(config, [], tmp_path)

    run_dir = next(Path(config["project"]).glob("*/run.json")).parent
    assert calls == [(Path(config["model"]["weights"]), False, "LibreYOLO9P2", "s")]
    saved = yaml.safe_load((run_dir / ".hydra/config.yaml").read_text())
    assert saved["model"]["model_class"] == "LibreYOLO9P2"

    checkpoint = run_dir / "weights" / "last.pt"
    assert checkpoint.parent.is_dir() and not checkpoint.parent.is_symlink()
    assert not (run_dir / "checkpoints").exists()
    checkpoint.write_bytes(b"p2 checkpoint")
    folder = str(run_dir.relative_to(tmp_path))
    pipeline.run_resume(folder, [f"resume={folder}"], tmp_path)

    assert calls[1] == (checkpoint, str(checkpoint), None, "s")
    record = rundir.read_record(run_dir)
    baseline_path = run_dir / "weights/initial.pt"
    assert record["provenance"]["baseline_weights"] == {
        "path": str(baseline_path.relative_to(tmp_path)),
        "sha256": provenance.file_sha256(baseline_path),
    }
    assert (tmp_path / record["provenance"]["weights"]["path"]).read_bytes() == b"initial weights"
