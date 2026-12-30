"""데이터셋 계보와 실험 연결의 회귀 검사."""

import pytest

from data.catalog import generate
from data.dataset_output import finalize_dataset
from tracking.run_index import refresh_index
from utils.dataset_catalog import INDEX, REGISTRY
from utils.file_io import read_csv, write_csv, write_json, write_yaml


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
