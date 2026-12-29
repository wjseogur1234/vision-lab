"""실험 이름 이관은 동일한 MLflow 실험과 실행을 유지한다."""

import mlflow
import pytest
from scripts.tracking.rename_experiments import migrate

from tracking import common

DATASET = "aihub110-person-100k-long640-filtered-s2-v1"
OLD = DATASET + "_baseline-eval"
NEW = "eval_110-f1"


def test_rename_preserves_history_and_reuses_group(tmp_path):
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    client = mlflow.MlflowClient(tracking_uri=uri)
    eid = client.create_experiment(OLD, tags={"kind": "eval"})
    run = client.create_run(eid, tags={"kind": "eval", "dataset": DATASET, "experiment.name": OLD})
    mid = run.info.run_id
    client.log_metric(mid, "score", 0.75)
    client.set_terminated(mid)
    assert migrate(client) == 1
    assert client.get_experiment(eid).name == OLD
    assert migrate(client, apply=True) == 1
    assert migrate(client, apply=True) == 0
    group = client.get_experiment_by_name(NEW)
    assert group.experiment_id == eid
    assert group.tags["dataset.name"] == DATASET
    assert group.tags["dataset.alias"] == "110-f1"
    assert group.tags["dataset.version"] == "v1"
    assert group.tags["dataset.resolution"] == "640"
    assert client.get_run(mid).data.tags["experiment.name"] == NEW
    assert client.get_run(mid).data.metrics["score"] == 0.75
    assert common.ensure_experiment(uri, NEW, kind="eval") == eid


def test_name_collision_prevents_partial_rename(tmp_path):
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'tracking.db'}")
    first = client.create_experiment("detect-person-all-640_baseline", tags={"kind": "train"})
    client.create_experiment(OLD, tags={"kind": "eval"})
    client.create_experiment(NEW, tags={"kind": "eval"})
    with pytest.raises(ValueError, match="충돌"):
        migrate(client, apply=True)
    assert client.get_experiment(first).name == "detect-person-all-640_baseline"
