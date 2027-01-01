"""데이터셋 계보와 실험 연결의 회귀 검사."""

import pytest

from data.catalog import generate
from data.dataset_output import finalize_dataset
from tracking.run_index import refresh_index
from utils.dataset_catalog import INDEX, REGISTRY
from utils.file_io import read_csv, read_yaml, write_csv, write_json, write_yaml


def _registry(repo):
    rows = [
        {"canonical_name": "parent", "aliases": ["old"], "uid": "ds-1"},
        {"canonical_name": "child", "aliases": ["alias"], "uid": "ds-2", "parent_ref": "old"},
    ]
    for row in rows:
        row.update(profile="full", release_key="full/" + row["canonical_name"],
                   status="verified", source_ids=["aihub:101"])
    write_yaml(repo / REGISTRY, {"schema_version": 1, "releases": rows,
                                "holds": [{"name": "mixed", "status": "conflict"}]})


def test_catalog_links_verified_identity_and_separates_legacy_and_smoke(tmp_path):
    _registry(tmp_path)
    data = tmp_path / "data/processed"
    for name in ("raw/parent", "raw/child", "raw/mixed", "raw/metadata", "smoke/child"):
        (data / name).mkdir(parents=True)
    (data / "raw/old").symlink_to("parent")
    row = {"kind": "eval", "dataset": "alias", "dataset_profile": "full", "dataset_uid": "ds-2",
           "release_key": "full/child", "input_status": "verified", "run_name": "one",
           "record": "one/run.json", "model": "test", "splits": "val", "status": "completed"}
    mismatch = dict(row, dataset_uid="ds-1", run_name="two")
    held = dict(row, dataset_uid="", release_key="", dataset="mixed", input_status="conflict",
                kind="train", run_name="three")
    write_csv(tmp_path / INDEX, list(row), [row, mismatch, held])
    root = generate(tmp_path).parent
    datasets = read_csv(root / "datasets.csv")
    assert len(datasets) == 4
    assert next(r for r in datasets if r["uid"] == "ds-2")["parent"] == "raw/parent"
    assert [r["catalog_path"] for r in read_csv(root / "experiments.csv")] == [
        "data/processed/raw/child", "", "data/processed/raw/mixed",
    ]
    assert "연결 미확인" in (root / "README.md").read_text()
    assert len(read_csv(root / "aliases.csv")) == 2


def test_catalog_updates_after_preparation_and_index_publication(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _registry(tmp_path)
    folder = tmp_path / "data/processed/raw/child"
    tmp = folder.with_suffix(".tmp")
    tmp.mkdir(parents=True)
    finalize_dataset(tmp, folder, {"summary": {"val": {"images": 2}}})
    root = tmp_path / "data/processed/catalog"
    assert not read_csv(root / "experiments.csv")
    jobs = (tmp_path / INDEX).parent
    write_json(jobs / "one/run.json", {
        "run_id": "uid", "kind": "eval", "dataset": "alias", "split": "val",
        "dataset_inputs": {"evaluation": {
            "profile": "full", "uid": "ds-2", "release_key": "full/child",
        }},
    })
    refresh_index(jobs)
    assert read_csv(root / "experiments.csv")[0]["catalog_path"] == "data/processed/raw/child"
    assert {p.name for p in root.iterdir()} == {
        "README.md", "lineage.md", "datasets.csv", "aliases.csv", "experiments.csv",
    }


def test_catalog_refuses_directory_link(tmp_path):
    data = tmp_path / "data/processed"
    (data / "raw").mkdir(parents=True)
    (data / "catalog").symlink_to("raw")
    with pytest.raises(ValueError, match="링크"):
        generate(tmp_path)
    assert not list((data / "raw").iterdir())


def test_manual_validation_only_links_matching_val_and_retains_mlflow(tmp_path, monkeypatch):
    monkeypatch.setenv("FIFTYONE_CATALOG_MODE", "manual")
    monkeypatch.setenv("FIFTYONE_PUBLIC_URL", "http://localhost:5151/")
    _registry(tmp_path)
    reg = read_yaml(tmp_path / REGISTRY)
    parent, child = reg["releases"]
    parent["fiftyone"] = {"name": "old-app"}
    child.update(counts={"train": 5, "val": 2}, split_digests={"val": "abc"})
    write_yaml(tmp_path / REGISTRY, reg)
    raw = tmp_path / "data/processed/raw"
    (raw / "mixed").mkdir(parents=True)
    (raw / "parent/images").mkdir(parents=True)
    write_json(raw / "child/annotations/val.json", {})
    (raw / "child/images").symlink_to("../parent/images")
    meta = raw / "metadata/child"
    write_json(meta / "build.json", {"counts": {"by_split": {"val": {"images": 2, "objects": 3}}}})
    for name in ("images.csv", "objects.csv"):
        (meta / name).touch()
    record = {
        "kind": "eval", "dataset": "alias", "dataset_uid": "ds-2", "release_key": "full/child",
        "input_status": "verified", "run_name": "one", "record": "one/run.json", "model": "test",
        "splits": "val", "status": "completed", "experiment_name": "eval_child",
        "mlflow_url": "http://localhost:5000/#/experiments/8/runs/abc", "fiftyone_search": "old",
    }
    write_csv(tmp_path / INDEX, list(record), [record])
    root = generate(tmp_path).parent
    assert "/datasets/" not in (root / "README.md").read_text()
    saved = {"name": "eval_child", "split_digest": "abc", "images": 2, "objects": 3}
    page = generate(tmp_path, validation={"ds-2": saved}).read_text()
    assert "[eval_child](http://localhost:5151/datasets/eval_child)" in page
    assert "/experiments/8/runs?workflowType=machine_learning" in page
    assert "old-app" not in page and "FiftyOne 검색어" not in page
    assert "eval_child" in (root / "lineage.md").read_text()
    assert read_csv(tmp_path / INDEX)[0]["fiftyone_search"] == "old"
    assert not read_csv(root / "experiments.csv")[0]["fiftyone_search"]
    current, = [r for r in read_csv(root / "datasets.csv") if r["fiftyone_url"]]
    assert current["image_root"] == "data/processed/raw/parent/images"
    assert current["fiftyone_split"] == "val" and current["fiftyone_objects"] == "3"
    with pytest.raises(TypeError, match="등록 목록 형식"):
        generate(tmp_path, validation=[])
    for change in ({"split_digest": "bad"}, {"images": 3}, {"objects": 4}):
        with pytest.raises(ValueError, match="검증본"):
            generate(tmp_path, validation={"ds-2": {**saved, **change}})
    assert generate(tmp_path).read_text() == page
    assert "/datasets/" not in generate(tmp_path, validation={}).read_text()

    monkeypatch.delenv("FIFTYONE_CATALOG_MODE")
    automatic = generate(tmp_path).read_text()
    assert "/datasets/old-app" in automatic and "FiftyOne 검색어" in automatic
    assert "/datasets/eval_child" not in automatic


def test_val_worker_catalog_shows_only_confirmed_saved_views(tmp_path, monkeypatch):
    monkeypatch.setenv("FIFTYONE_CATALOG_MODE", "val")
    _registry(tmp_path)
    reg = read_yaml(tmp_path / REGISTRY)
    reg["releases"][1].update(counts={"val": 1}, split_digests={"val": "abc"})
    write_yaml(tmp_path / REGISTRY, reg)
    write_json(tmp_path / "data/processed/raw/child/annotations/val.json",
               {"images": [{"id": 1}], "annotations": []})
    run = {
        "kind": "eval", "dataset": "alias", "dataset_uid": "ds-2", "release_key": "full/child",
        "input_status": "verified", "run_name": "one", "record": "one/run.json", "model": "test",
        "splits": "val", "status": "completed", "run_id": "selected", "fiftyone_search": "stale",
    }
    write_csv(tmp_path / INDEX, list(run), [run, dict(run, run_id="pending")])
    saved = {"name": "eval_child", "split_digest": "abc", "images": 1, "objects": 0,
             "views": {"selected": "test · all"}}
    root = generate(tmp_path, validation={"ds-2": saved}).parent
    page = generate(tmp_path).read_text()
    assert "test · all" in page and "stale" not in page
    assert "fiftyone.review=true" in page
    assert (tmp_path / "outputs/fiftyone/val/validation.json").exists()
    assert not (tmp_path / "outputs/fiftyone/manual/validation.json").exists()
    assert [r["fiftyone_search"] for r in read_csv(root / "experiments.csv")] == ["test · all", ""]
