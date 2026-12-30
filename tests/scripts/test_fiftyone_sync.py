"""Incremental MLflow import behavior without a running FiftyOne instance."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tracking import run_catalog

ROOT = Path(__file__).resolve().parents[2] / "scripts/review/fiftyone"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setitem(sys.modules, "run_catalog", run_catalog)
    return _load("sync")


def _item(local_id, kind="eval", **updates):
    return {
        "local_id": local_id, "kind": kind, "manifest": "sha", "linked": True,
        "finished": True, "invalid": False, "experiment_id": "4",
        "experiment_name": "people", "artifact_uri": "uri", **updates,
    }


def test_poll_follows_new_publications_and_repairs_missing_links(worker, monkeypatch):
    runs = {"cmp": _item("c", "compare"), "a": _item("a"), "b": _item("b", finished=False),
            "x": _item("x", invalid=True), "t": _item("t", "train")}
    monkeypatch.setattr(worker, "listings", lambda uri: runs)
    folders = []

    def project(root, store, mid, item):
        folders.append(root)
        return root / mid

    monkeypatch.setattr(worker, "project_review_run", project)
    known, calls = {}, []

    def apply(run, item, ready):
        if item["kind"] == "compare" and not {"a", "b"} <= ready:
            return None
        calls.append(run.name)
        return True

    def poll():
        worker.synchronize("uri", Path("."), known, apply)

    poll()
    assert calls == ["a"]
    runs["b"]["finished"] = True
    poll()
    poll()
    assert calls == ["a", "b", "cmp"]
    runs["a"]["linked"] = False
    poll()
    runs["a"]["linked"] = True
    runs["b"]["manifest"] = "updated"
    poll()
    assert calls[-2:] == ["a", "b"]
    runs["b"]["invalid"] = True
    poll()
    assert "b" not in known
    assert all(not path.exists() for path in folders)


def test_poll_retries_only_the_failed_run_and_recovers_after_outage(worker, monkeypatch):
    now = [42]
    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=lambda: now[0]))
    runs = {mid: _item(mid) for mid in ("bad", "ok")}
    monkeypatch.setattr(worker, "listings", lambda uri: runs)
    known, calls = {}, []

    def project(root, store, mid, item):
        calls.append(mid)
        if mid == "bad" and now[0] == 42:
            raise ValueError("corrupt")
        return root / mid

    monkeypatch.setattr(worker, "project_review_run", project)

    def poll():
        worker.synchronize("uri", Path("."), known, lambda *args: True)

    poll()
    poll()
    assert calls == ["bad", "ok"]
    now[0] += 61
    poll()
    assert calls == ["bad", "ok", "bad"]
    assert known["bad"][1]

    def offline(uri):
        raise TimeoutError()

    monkeypatch.setattr(worker, "listings", offline)
    with pytest.raises(TimeoutError):
        poll()
    assert set(known) == {"bad", "ok"}


@pytest.mark.parametrize("field", ["image_id", "coco_id"])
def test_target_matches_split_ids_and_paths_for_both_catalog_schemas(tmp_path, monkeypatch, field):
    folder = tmp_path / "full/people"
    (folder / "annotations").mkdir(parents=True)
    (folder / "annotations/val.json").write_text(json.dumps({
        "images": [{"id": 3, "file_name": "a.jpg"}, {"id": 8, "file_name": "b.jpg"}],
        "annotations": [],
    }))
    release = {"canonical_name": "people", "counts": {"val": 2}, "split_digests": {"val": "a"},
               "fiftyone": {"name": "people", "registration_id": "registered"}}
    paths = [str(folder / "images/b.jpg"), str(folder / "images/a.jpg")]

    def values(columns):
        assert columns == ["id", field, "filepath"]
        return ["first", "second"], [8, 3], paths

    dataset = SimpleNamespace(
        name="people", persistent=True, reload=lambda: None, info={},
        has_sample_field=lambda key: key in {"ground_truth", field, "source"},
        match=lambda _: SimpleNamespace(values=values),
    )
    checked = []
    monkeypatch.setitem(sys.modules, "fiftyone", SimpleNamespace(
        load_dataset=lambda name: dataset, ViewField=str,
    ))
    monkeypatch.setitem(sys.modules, "catalog", SimpleNamespace(
        ROOT=tmp_path, registration=lambda ref: release if ref == "alias" else None,
        check_registration=lambda data, row: checked.append((data.name, row["fiftyone"])),
    ))
    target = _load("target").ReviewTarget
    record = {"dataset": "alias", "split": "val"}
    cache = {}
    result = target.for_record(record, cache)
    assert result is target.for_record(record, cache)
    assert result.sample_ids == {3: "second", 8: "first"}
    assert checked == [("people", release["fiftyone"])]
    assert field in result.visible and "video" not in result.visible
    paths.reverse()
    with pytest.raises(ValueError, match="filepath"):
        target.for_record(record, {})
    with pytest.raises(ValueError, match="Unverified"):
        target.for_record(dict(record, dataset="unknown"), {})
