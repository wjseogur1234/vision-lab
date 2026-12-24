"""MLflow 연결, 공통 태그, 설정 차이, 데이터셋과 모델 등록을 검사한다."""

import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import URLError

import mlflow
import pytest

from tracking import common
from tracking.schema import EXPERIMENT_KIND
from utils.file_io import read_json


@pytest.mark.parametrize("status", [200, 503])
def test_check_server_uses_health_url_and_timeout(monkeypatch, status):
    def urlopen(url, *, timeout):
        assert url == "http://mlflow:5000/health"
        assert timeout == 5
        return nullcontext(SimpleNamespace(status=status))

    monkeypatch.setattr(common, "urlopen", urlopen)
    if status == 200:
        common.check_server("http://mlflow:5000/")
    else:
        with pytest.raises(ConnectionError, match="HTTP 503"):
            common.check_server("http://mlflow:5000")


def test_check_server_reports_connection_failure(monkeypatch):
    def urlopen(url, *, timeout):
        raise URLError("offline")

    monkeypatch.setattr(common, "urlopen", urlopen)
    with pytest.raises(ConnectionError, match="offline"):
        common.check_server("http://mlflow:5000")


def test_check_run_limits_requests_and_restores_environment(monkeypatch):
    def check_server(uri, timeout):
        assert uri == "http://mlflow:5000"
        assert timeout == 5

    class FakeClient:
        def __init__(self, tracking_uri):
            assert tracking_uri == "http://mlflow:5000"

        def get_run(self, run_id):
            assert run_id == "id"
            assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "5"
            assert os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] == "0"
            raise ValueError("missing")

    monkeypatch.setattr(common, "check_server", check_server)
    monkeypatch.setattr(common.mlflow, "MlflowClient", FakeClient)
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "90")
    monkeypatch.delenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", raising=False)
    with pytest.raises(ValueError, match="missing"):
        common.check_run("http://mlflow:5000", "id")

    assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "90"
    assert "MLFLOW_HTTP_REQUEST_MAX_RETRIES" not in os.environ


def test_extended_tags_shared_keys_and_empty_baseline():
    tags = common.extended_tags(
        experiment_type="evaluation",
        objective="baseline_eval",
        change_target="none",
        change_method="pretrained",
        model_role="initial_baseline",
        dataset="detect-person-all-640",
        dataset_hash="8ed478d6be04",
        baseline_run_id="  ",
    )
    assert tags["dataset.version"] == "detect-person-all-640@8ed478d6be04"
    assert tags["baseline.run_id"] == "none"
    assert tags["current_best.run_id"] == "none"
    assert tags["change.scope"] == "single"
    assert tags["change.secondary_targets"] == "none"
    assert tags["experiment.status"] == "valid"


def test_record_config_diff_saves_same_change_as_tags(tmp_path: Path, monkeypatch):
    load = Mock(return_value=({"inference": {"imgsz": 640}}, "base"))
    monkeypatch.setattr(common, "load_baseline_config", load)
    config = {"tracking": {"baseline_run_id": "run-id"}, "inference": {"imgsz": 960}}

    tags = common.record_config_diff(config, tmp_path, tmp_path / "run", tracking_uri="local")
    load.assert_called_once_with("local", "run-id", tmp_path)
    document = read_json(tmp_path / "run" / "config_diff.json")
    assert document["baseline_run_name"] == "base"
    assert document["changed"] == [{"key": "inference.imgsz", "baseline": 640, "current": 960}]
    assert tags["diff.count"] == "1"
    assert tags["diff.summary"] == document["summary"]


def test_ensure_experiment_reuses_group_created_by_concurrent_run(monkeypatch):
    client = Mock()
    client.get_experiment_by_name.side_effect = [
        None,
        SimpleNamespace(experiment_id="11", tags={"mlflow.experimentKind": EXPERIMENT_KIND}),
    ]
    error = mlflow.exceptions.MlflowException("duplicate")
    error.error_code = "RESOURCE_ALREADY_EXISTS"
    client.create_experiment.side_effect = error
    monkeypatch.setattr(mlflow, "MlflowClient", lambda **kwargs: client)
    select = Mock()
    monkeypatch.setattr(mlflow, "set_experiment", select)
    assert common.ensure_experiment(None, "ds_baseline") == "11"
    select.assert_called_once_with("ds_baseline")


@pytest.mark.parametrize("kind", ["train", "eval", "compare"])
def test_experiment_kind_is_independent_of_mlflow_type(tmp_path, kind):
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    client = mlflow.MlflowClient(tracking_uri=uri)
    eid = common.ensure_experiment(uri, "group", kind=kind)
    assert client.get_experiment(eid).tags["kind"] == kind
    assert client.get_experiment(eid).tags["mlflow.experimentKind"] == EXPERIMENT_KIND
    assert common.ensure_experiment(uri, "group", kind=kind) == eid
    with pytest.raises(ValueError, match="기존 실험 종류"):
        common.ensure_experiment(uri, "group", kind="eval" if kind == "train" else "train")


def test_ensure_experiment_dataset_external_model_and_baseline_config(tmp_path: Path):
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    exp_id = common.ensure_experiment(tracking_uri, "person-detection/train")
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment(exp_id)
    assert exp.tags["mlflow.experimentKind"] == EXPERIMENT_KIND

    ds_dir = tmp_path / "data" / "processed" / "full" / "detect-person-all-640"
    ds_dir.mkdir(parents=True)
    local_run_dir = tmp_path / "outputs" / "runs" / "detect" / "tr-001"
    local_run_dir.mkdir(parents=True)
    (local_run_dir / "config.yaml").write_text("train:\n  imgsz: 640\n", encoding="utf-8")

    with mlflow.start_run(experiment_id=exp_id, run_name="tr-001__yolo9_p2-s__finetuning-vanilla__all640") as active:
        mlflow.set_tag("local.run_dir", "outputs/runs/detect/tr-001")
        dataset = common.log_dataset_input(
            ds_dir,
            "detect-person-all-640",
            "train",
            "8ed478d6be04",
            context="training",
            dataset_source="101,110",
            split_hash="12ea96177138",
        )
        assert dataset.source.uri == ds_dir.resolve().as_uri()
        lm_id = common.create_external_logged_model(
            name="yolo9_p2-s__tr-001",
            source_run_id=active.info.run_id,
            experiment_id=exp_id,
            params={"imgsz": "640"},
            tags={"model.role": "candidate"},
        )
        run_id = active.info.run_id

    version = common.register_logged_model(
        tracking_uri=tracking_uri,
        logged_model_id=lm_id,
        role="current_best",
        model_family="yolo9_p2-s",
    )
    mv = client.get_model_version_by_alias("person-detector", "champion")
    assert str(mv.version) == version

    base_cfg, base_name = common.load_baseline_config(tracking_uri, run_id, tmp_path)
    assert base_cfg == {"train": {"imgsz": 640}}
    assert base_name == "tr-001__yolo9_p2-s__finetuning-vanilla__all640"
