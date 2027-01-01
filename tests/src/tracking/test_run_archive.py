"""MLflow에 게시하고 검증한 파일만 교체한다."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from tracking import run_archive as archive
from tracking import run_catalog as catalog
from tracking import run_index
from utils.file_io import read_csv, write_yaml

MID = "a" * 32
STAMP = "2026-12-29-00-00-00-000000"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    local = archive.ROOT / STAMP
    local.mkdir(parents=True)
    uri = f"mlflow-artifacts:/1/{MID}/artifacts"
    remote = archive.location(archive.STORE, "1", MID, uri)
    remote.mkdir(parents=True)
    run = SimpleNamespace(
        info=SimpleNamespace(run_id=MID, experiment_id="1", artifact_uri=uri),
        data=SimpleNamespace(tags={}),
    )
    record = {
        "kind": "eval", "run_name": STAMP, "run_id": "uid", "status": "completed",
        "split": "val", "mlflow": {"experiment_id": "1", "run_id": MID},
    }
    (local / "run.json").write_text(json.dumps(record))
    (local / ".hydra").mkdir()
    (local / ".hydra/config.yaml").write_text("tracking: {}")
    for name in ["predictions.json", "metrics.json", "matches.jsonl", "log.txt"]:
        (local / name).write_text("original")

    def upload(mid, path, subdir):
        assert mid == MID
        dest = remote / (subdir or "")
        dest.mkdir(exist_ok=True)
        shutil.copyfile(path, dest / Path(path).name)

    client = SimpleNamespace(
        log_artifact=upload,
        log_dict=lambda mid, files, name: (remote / name).write_text(json.dumps(files)),
        set_tag=lambda mid, key, value: run.data.tags.update({key: value}),
    )
    return client, run, local, remote


def test_publish_clear_and_rebuild_links(store):
    client, run, local, remote = store
    extra = local / "notes.txt"
    extra.write_text("private")
    args = client, run, local
    count, files = archive.archive(*args, apply=False, options={})
    assert count == 6 and not any(remote.iterdir())
    assert archive.archive(*args, apply=True, options={}) == (count, files)
    for name in files:
        assert (local / name).is_symlink()
        assert (local / name).samefile(remote / archive.artifact_name(name))
    assert not extra.is_symlink() and not (remote / extra.name).exists()
    assert archive.archive(*args, apply=True, options={})[0] == 0
    (local / "log.txt").unlink()
    checksum = run.data.tags[archive.TAG]
    assert archive.project(local.parent, remote, checksum) == local
    assert (local / "log.txt").samefile(remote / "log.txt")
    (remote / "metrics.json").write_text("corrupt")
    with pytest.raises(ValueError, match="손상"):
        archive.project(local.parent, remote, checksum)


def test_unpublished_raw_data_can_be_added_later(store):
    client, run, local, remote = store
    options = {"log_predictions": False}
    archive.archive(client, run, local, apply=True, options=options)
    assert not (remote / "predictions.json").exists()
    assert not (local / "matches.jsonl").is_symlink()
    archive.archive(client, run, local, apply=True, options=options, include_raw=True)
    assert (local / "matches.jsonl").samefile(remote / "matches.jsonl")
    assert archive.archive(client, run, local, apply=True, options=options)[0] == 0


def test_conflicting_remote_file_and_local_changes_are_preserved(store):
    client, run, local, remote = store
    (remote / "log.txt").write_text("different")
    with pytest.raises(ValueError, match="원본"):
        archive.archive(client, run, local, apply=True, options={})
    assert (remote / "log.txt").read_text() == "different"
    assert (local / "log.txt").read_text() == "original"
    assert not (remote / archive.MANIFEST).exists()


def test_publication_error_preserves_working_files(store):
    client, run, local, remote = store
    client.log_artifact = lambda *args: (remote / "log.txt").write_text("partial")
    with pytest.raises(ValueError, match="업로드 해시"):
        archive.archive(client, run, local, apply=True, options={})
    assert (local / "log.txt").read_text() == "original"
    assert not any(path.is_symlink() for path in local.rglob("*"))
    assert not run.data.tags


def test_resume_detaches_before_append(store):
    client, run, local, remote = store
    record = json.loads((local / "run.json").read_text())
    record["kind"] = "train"
    (local / "run.json").write_text(json.dumps(record))
    archive.archive(client, run, local, apply=True, options={})
    archive.checkout(local)
    (local / "log.txt").write_text("resumed")
    assert (remote / "log.txt").read_text() == "original"
    record["resumes"] = [{"number": 1}]
    (local / "run.json").write_text(json.dumps(record))
    archive.archive(client, run, local, apply=True, options={})
    assert (local / "log.txt").is_symlink()
    assert (remote / "log.txt").read_text() == "resumed"


def test_review_uses_only_published_valid_mlflow_runs(store, monkeypatch, tmp_path):
    client, run, local, remote = store
    archive.archive(client, run, local, apply=True, options={})
    tags = {"kind": "eval", "local.run_id": "uid", **run.data.tags}
    info = dict(vars(run.info), status="FINISHED", lifecycle_stage="active")

    def pages(uri, key, **params):
        if key == "experiments":
            yield {"experiment_id": "1"}
        else:
            yield {"info": info, "data": {"tags": [
                {"key": k, "value": v} for k, v in tags.items()
            ]}}

    monkeypatch.setattr(catalog, "_pages", pages)
    review = tmp_path / "review"
    tags["experiment.status"] = "invalid"
    catalog.project_review(review, archive.URI, archive.STORE)
    assert not review.exists()
    tags["experiment.status"] = "valid"
    local.rename(tmp_path / "detached")
    catalog.project_review(review, archive.URI, archive.STORE)
    assert (review / STAMP / "matches.jsonl").samefile(remote / "matches.jsonl")
    assert not (review / STAMP / "log.txt").exists()
    assert catalog.resolve("runs:/" + MID) == local
    assert (local / "predictions.json").samefile(remote / "predictions.json")
    info["artifact_uri"] = "mlflow-artifacts:/1/../another-run"
    with pytest.raises(ValueError, match="저장소 경로"):
        catalog.project_review(review, archive.URI, archive.STORE)


def test_index_uses_current_mlflow_title_and_verified_workspace(store, monkeypatch):
    monkeypatch.delenv("FIFTYONE_CATALOG_MODE", raising=False)
    client, run, local, remote = store
    record = json.loads((local / "run.json").read_bytes())
    record.update(
        mlflow_run_name=STAMP, experiment_name="old", role="finetuned", model_id="model.best",
        protocol={"conf_fixed": 0.25, "iou_match": 0.5},
        dataset_inputs={"evaluation": {"uid": "review"}},
    )
    (local / "run.json").write_text(json.dumps(record))
    archive.archive(client, run, local, apply=True, options={})
    original = (remote / "run.json").read_bytes()
    tags = {"local.run_id": "uid", "kind": "eval", **run.data.tags}
    title = STAMP + " model-best"
    info = dict(vars(run.info), run_name=title, experiment_name="eval_110-f1", status="FINISHED")
    monkeypatch.setattr(catalog, "_runs", lambda uri: [(info, tags, "eval")])
    monkeypatch.setenv("MLFLOW_PUBLIC_URL", "https://example.org/mlflow/")
    monkeypatch.setenv("FIFTYONE_PUBLIC_URL", "https://example.org/review/")
    monkeypatch.setenv("REVIEW_DATASET", "people")
    write_yaml(Path("data/registry/datasets.yaml"), {
        "schema_version": 1, "releases": [{
            "canonical_name": "people", "profile": "full", "uid": "review",
            "status": "verified", "aliases": ["old-people"],
        }],
    })

    def entry():
        [row] = read_csv(run_index.refresh_index(archive.ROOT))
        return row

    row = entry()
    assert row["experiment_name"] == "eval_110-f1"
    assert row["recorded_experiment_name"] == "old"
    assert row["mlflow_run_name"] == title
    assert row["mlflow_url"] == f"https://example.org/mlflow/#/experiments/1/runs/{MID}"
    assert row["fiftyone_search"] == "model · best"
    page = Path("outputs/reports/index.md").read_text()
    assert "[FiftyOne](https://example.org/review)" in page
    assert f"[model-best]({row['mlflow_url']})" in page
    assert f"../workspace/detect/{STAMP}/run.json" in page
    assert row["fiftyone_search"] in page
    assert row["mlflow_url"] in Path("outputs/reports/lineage.md").read_text()
    assert entry() == row

    monkeypatch.setenv("FIFTYONE_CATALOG_MODE", "val")
    tags["fiftyone.status"] = "pending_selection"
    assert not entry()["fiftyone_search"]
    tags["fiftyone.status"] = "linked"
    assert not entry()["fiftyone_search"]
    tags["mlflow.note.content"] = "**Vision Lab** · **FiftyOne** · [view](/datasets/a)\n\n---"
    assert entry()["fiftyone_search"] == "model · best"
    monkeypatch.delenv("FIFTYONE_CATALOG_MODE")
    monkeypatch.setenv("REVIEW_DATASET", "another")
    assert entry()["fiftyone_search"] == "model · best"
    monkeypatch.setenv("REVIEW_DATASET", "old-people")
    assert entry()["fiftyone_search"] == "model · best"
    (local / "matches.jsonl").unlink()
    assert not entry()["fiftyone_search"]
    tags["local.run_id"] = "wrong"
    blocked = entry()
    assert blocked["status"] == "invalid" and not blocked["mlflow_url"]
    assert (remote / "run.json").read_bytes() == original

    def offline(uri):
        raise OSError("offline")

    monkeypatch.setattr(catalog, "_runs", offline)
    unavailable = entry()
    assert unavailable["status"] == "completed"
    assert not unavailable["mlflow_url"] and not unavailable["fiftyone_search"]


def test_sync_only_changes_legacy_workspace_tags(store):
    from tracking.mlflow_views import _sync_workspace_tags

    client, run, local, _ = store
    tags = run.data.tags
    previous = f"outputs/runs/detect/{STAMP}"
    tags.update({"local.run_dir": previous, "run_dir": previous, "custom": previous})
    assert _sync_workspace_tags(client, run, local, apply=False) == 2
    assert tags["local.run_dir"] == previous
    tags["run_dir"] = "custom/location"
    assert _sync_workspace_tags(client, run, local, apply=True) == 1
    assert tags["local.run_dir"] == str(local)
    assert tags["run_dir"] == "custom/location" and tags["custom"] == previous
    assert _sync_workspace_tags(client, run, local, apply=True) == 0


def test_review_projects_manifested_cases_and_rejects_modified_csv(store, tmp_path):
    client, run, local, remote = store
    (local / "per_image.csv").write_text("image_id,tp,fp,fn\n3,1,0,0\n")
    table = local / "qualitative/cases.csv"
    table.parent.mkdir()
    table.write_text("case_type,image_id,file_name\ntp_sample,3,a.jpg\n")
    archive.archive(client, run, local, apply=True, options={})
    item = {
        "kind": "eval", "finished": True, "invalid": False, "experiment_id": "1",
        "local_id": "uid", "artifact_uri": run.info.artifact_uri,
        "manifest": run.data.tags[archive.TAG],
    }
    root = tmp_path / "project"
    projected = catalog.project_review_run(root, archive.STORE, MID, item)
    assert (projected / "qualitative/cases.csv").samefile(remote / "qualitative/cases.csv")
    assert (projected / "per_image.csv").samefile(remote / "per_image.csv")
    assert not (projected / "log.txt").exists()
    (remote / "qualitative/cases.csv").write_text("changed")
    with pytest.raises(ValueError, match="해시"):
        catalog.project_review_run(tmp_path / "broken", archive.STORE, MID, item)
    assert not (tmp_path / "broken").exists()
