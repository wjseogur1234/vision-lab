"""실제 MLflow 저장소에서 실행 파일과 양방향 링크를 검증한다."""

from pathlib import Path

import pytest
from mlflow import MlflowClient

from tracking import layout, mlflow_views, session
from tracking.mlflow_views import NOTE, on_finish, publish
from utils.file_io import read_json, write_json, write_yaml


@pytest.fixture
def store(tmp_path):
    uri = f"sqlite:///{tmp_path / 'test.db'}"
    client = MlflowClient(tracking_uri=uri)
    root = tmp_path / "runs" / "detect"
    groups = {}

    def create(kind, *, options=None, note="연구자 메모", **fields):
        if kind not in groups:
            groups[kind] = client.create_experiment(
                kind, artifact_location=(tmp_path / "artifacts" / kind).as_uri()
            )
        folder, record = layout.allocate(root, kind, kind)
        tags = {"kind": kind, "local.run_id": record["run_id"], NOTE: note}
        mid = client.create_run(groups[kind], tags=tags).info.run_id
        client.set_terminated(mid)
        record.update(
            status="completed", dataset={"name": "example"}, model_id="detector",
            mlflow={"experiment_id": groups[kind], "run_id": mid},
        )
        record.update(fields)
        write_json(folder / "run.json", record)
        write_yaml(folder / ".hydra/config.yaml", {"tracking": options or {"kind": "mlflow"}})
        (folder / "log.txt").write_text(f"{kind} 종료\n")
        return folder, record["run_id"], mid

    return root, uri, client, create


def test_existing_run_links_and_files_are_idempotent(store):
    root, uri, client, create = store
    train, tid, mt = create("train")
    _, iid, mi = create("infer", source_model={"run_id": tid}, train_mlflow_run_id=mt)
    a, aid, ma = create("eval", source_model={"run_id": tid}, source_prediction_run_id=iid)
    _, bid, mb = create("eval")
    pair, _, mc = create("compare", source_models={
        "run_a": {"model_id": "a", "evaluation_run_id": aid, "evaluation_mlflow_run_id": ma},
        "run_b": {"model_id": "b", "evaluation_run_id": bid, "evaluation_mlflow_run_id": mb},
    })
    (a / "per_image.csv").write_text("image_id\n1\n")
    (a / "matches.jsonl").write_text("{}\n")
    (a / "predictions.json").write_text("[]")
    (train / "log-rank001.txt").write_text("worker")
    (train / "best.pt").write_bytes(b"private")
    (pair / "comparison.csv").write_text("delta\n0\n")
    home, planned = publish(root, uri)
    assert home.startswith("#/compare-experiments/")
    assert planned["notes"] == 5 and planned["files"] > 0
    assert client.get_run(ma).data.tags[NOTE] == "연구자 메모"
    assert not client.list_artifacts(ma)
    assert publish(root, uri, apply=True) == (home, planned)

    def description(mid):
        return client.get_run(mid).data.tags[NOTE]

    for left, right in ((mt, mi), (mt, ma), (mi, ma), (ma, mc), (mb, mc)):
        assert f"/runs/{right})" in description(left)
        assert f"/runs/{left})" in description(right)
    assert "입력 (A)" in description(mc) and "입력 (B)" in description(mc)
    assert f"/runs/{mc}/artifactPath/comparison.csv" in description(mc)
    assert f"/runs/{ma}/artifactPath/log.txt" in description(ma)
    assert Path(client.download_artifacts(mt, "log-rank001.txt")).read_text() == "worker"
    assert "best.pt" not in {f.path for f in client.list_artifacts(mt)}
    assert {f.path for f in client.list_artifacts(ma)} == {"run.json", "log.txt", "per_image.csv"}
    client.set_tag(ma, NOTE, description(ma) + "\n\n## 무효 처리\n사유")
    assert publish(root, uri, apply=True)[1] == {"runs": 5}
    assert description(ma).endswith("연구자 메모\n\n## 무효 처리\n사유")
    assert publish(root, uri, include_raw=True, apply=True)[1]["files"] == 2
    assert publish(root, uri, include_raw=True)[1]["files"] == 0


def test_resume_failure_publishes_closed_log_without_masking_error(store):
    root, uri, client, create = store
    run, _, mid = create("train")
    publish(root, uri, apply=True)
    options = {"kind": "mlflow", "uri": uri}
    with pytest.raises(RuntimeError, match="재개 실패"), on_finish(run, options):
        record = read_json(run / "run.json")
        record.update(status="failed", resumes=[{"number": 1}])
        write_json(run / "run.json", record)
        with (run / "log.txt").open("a") as log:
            log.write("재개 실패\n")
        raise RuntimeError("재개 실패")
    for name in ("log.txt", "run.json"):
        actual = Path(client.download_artifacts(mid, name)).read_bytes()
        assert actual == (run / name).read_bytes()


def test_artifact_opt_out_and_no_local_tracking_uploads(store, monkeypatch):
    root, uri, client, create = store
    run, _, mid = create("infer", options={"kind": "mlflow", "log_artifacts": False})
    (run / "predictions.json").write_text("[]")
    publish(root, uri, apply=True, include_raw=True)
    assert not client.list_artifacts(mid)
    assert "실행 로그" not in client.get_run(mid).data.tags[NOTE]
    monkeypatch.setattr(mlflow_views, "publish", lambda *a, **kw: pytest.fail("local"))
    with on_finish(run, {"kind": "none"}):
        pass


def test_failure_before_trainer_start_creates_one_failed_run(store, monkeypatch, tmp_path):
    root, uri, client, _ = store
    eid = client.create_experiment("train", artifact_location=(tmp_path / "files").as_uri())
    monkeypatch.setattr(mlflow_views.common, "ensure_experiment", lambda *args, **kw: eid)
    folder, fields = layout.allocate(root, "train", "train")
    record = session.new_training_record(folder, tmp_path, task="detect")
    record.update(fields, model="detector")
    options = {"kind": "mlflow", "uri": uri}
    write_yaml(folder / ".hydra/config.yaml", {"tracking": options})

    with (
        pytest.raises(ValueError, match="데이터 검사"),
        on_finish(folder, options),
        session.training_attempt(folder, record, record) as progress,
    ):
        progress.stage = "data_check"
        raise ValueError("데이터 검사 실패")

    saved = read_json(folder / "run.json")
    mid = saved["mlflow"]["run_id"]
    assert saved["execution"]["failed_stage"] == "data_check"
    assert client.get_run(mid).info.status == "FAILED"
    assert "데이터 검사 실패" in Path(client.download_artifacts(mid, "log.txt")).read_text()
    assert publish(root, uri, apply=True)[1] == {"runs": 1}
    assert len(client.search_runs([eid])) == 1


def test_mismatched_identity_blocks_writes(store):
    root, uri, client, create = store
    _, _, mid = create("eval")
    client.set_tag(mid, "local.run_id", "different")
    with pytest.raises(ValueError, match="실행 정보 불일치"):
        publish(root, uri, apply=True)
    assert client.get_run(mid).data.tags[NOTE] == "연구자 메모"
    assert not client.list_artifacts(mid)
