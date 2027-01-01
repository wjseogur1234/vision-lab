"""Incremental MLflow import behavior without a running FiftyOne instance."""

import hashlib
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
    folder = tmp_path / "raw/people"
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


def test_counts_require_the_exact_images_and_verified_totals(tmp_path):
    filters = _load("features")
    table = tmp_path / "per_image.csv"
    target = SimpleNamespace(images={4: {"file_name": "a.jpg"}}, annotations={4: {7: []}})
    totals = {"tp": 1, "fp": 2, "fn": 0}

    def load(rows):
        table.write_text("image_id,file_name,gt,pred,tp,fp,fn\n" + rows)
        record = {"per_image_sha256": hashlib.sha256(table.read_bytes()).hexdigest()[:12]}
        return filters.read_counts(tmp_path, target, record, totals)

    row = "4,a.jpg,1,3,1,2,0\n"
    assert load(row) == {4: (1, 2, 0)}
    with pytest.raises(ValueError, match="hash mismatch"):
        filters.read_counts(tmp_path, target, {"per_image_sha256": "bad"}, totals)
    with pytest.raises(ValueError, match="Wrong image"):
        load(row.replace("a.jpg", "other.jpg"))
    with pytest.raises(ValueError, match="Inconsistent"):
        load(row + row)
    with pytest.raises(ValueError, match="Incorrect split"):
        load("")
    with pytest.raises(ValueError, match="Incorrect split"):
        load("4,a.jpg,1,2,0,2,1\n")


def test_review_features_join_tp_and_fn_by_annotation_use_predicted_fp_and_keep_tags():
    filters = _load("features")
    target = SimpleNamespace(
        images={5: {"width": 100, "height": 100}},
        annotations={5: {2: [10, 10, 40, 40], 6: [0, 5, 10, 10]}},
    )
    run = {"run_id": "12345678-uuid", "prediction_field": "pred_x", "missed_field": "eval_x_fn"}
    a = {"bounding_box": [.1, .1, .4, .4], "tags": ["accepted"]}
    b = {"bounding_box": [0, .05, .1, .1]}
    sample = {
        "ground_truth": {"detections": [a, b]},
        "pred_x": {"detections": [
            dict(b, result="tp", coco_id=2), dict(a, result="fp"),
        ]},
        "eval_x_fn": {"detections": [dict(b, result="fn", coco_id=6)]},
    }
    original = json.dumps(sample)
    tables = [(run, {5: (1, 1, 1)})]
    patches = filters.patch_sample(sample, target, 5, tables, ({}, {}), True)
    assert json.dumps(sample) == original
    assert not any(k.endswith(("tags", "bounding_box")) for k in patches)
    assert patches["pred_x.detections.0.size_bucket"] == "medium"
    assert patches["pred_x.detections.1.area_px"] == 1600
    assert patches["eval_x_fn.detections.0.size_bucket"] == "small"
    assert patches["eval_x_fn.detections.0.touches_border"] is True
    assert patches["ground_truth.detections.1.coco_id"] == 6
    assert patches["density"] == "multiple"
    assert [patches[f"{k}_12345678"] for k in ("tp", "fp", "fn")] == [1, 1, 1]
    with pytest.raises(ValueError, match="Stored label mismatch"):
        filters.patch_sample(sample, target, 5, [(run, {5: (1, 0, 1)})], ({}, {}), False)
    a["bounding_box"][0] = 0.2
    with pytest.raises(ValueError, match="Edited ground truth"):
        filters.patch_sample(sample, target, 5, tables, ({}, {}), True)


def test_history_freezes_completed_runs_and_opt_in_survives_restarts(worker, tmp_path, monkeypatch):
    a, b, c, new, clone = (letter * 32 for letter in "abcde")
    runs = {
        a: _item("old-a"), b: _item("old-b"), c: _item("old-c", "compare"),
        new: _item("new", finished=False),
    }
    history = tmp_path / "val/history.json"
    known, imported, status = {}, [], {}
    monkeypatch.setattr(worker, "listings", lambda uri: runs)
    monkeypatch.setattr(worker, "project_review_run", lambda root, store, mid, run: root / mid)

    def apply(path, item, ready):
        imported.append(path.name)
        return True

    def report(uri, mid, item, value):
        status[mid] = value

    def poll(registered=()):
        worker.synchronize("uri", tmp_path, known, apply, history_path=history,
                           on_status=report, registered=registered)

    poll()
    assert not imported and status == dict.fromkeys((a, b, c), "pending_selection")
    assert json.loads(history.read_bytes()) == {a: "old-a", b: "old-b", c: "old-c"}
    runs[new]["finished"] = True
    runs[clone] = _item("old-a")
    runs[b]["review_selected"] = True
    poll()
    poll()
    assert imported == [b, new] and status[new] == status[b] == "linked"
    assert status[clone] == "pending_selection"
    known.clear()
    runs[b]["review_selected"] = False
    poll(registered={b})
    assert imported == [b, new, b, new]
    assert new not in json.loads(history.read_bytes())
    history.write_text("[]")
    with pytest.raises(ValueError, match="Invalid review history"):
        poll()
    assert history.read_text() == "[]"


def test_comparison_does_not_import_deferred_sources(worker, monkeypatch, tmp_path):
    a, b, compare, other = (letter * 32 for letter in "abcd")
    runs = {a: _item("a"), b: _item("b")}
    path = tmp_path / "history.json"
    worker.load_history(path, runs)
    runs[compare] = _item("c", "compare")
    runs[b]["review_selected"] = True
    calls, known = [], {}
    monkeypatch.setattr(worker, "listings", lambda uri: runs)
    monkeypatch.setattr(worker, "project_review_run", lambda root, store, mid, run: root / mid)

    def apply(folder, run, ready):
        calls.append(folder.name)
        if folder.name == compare:
            run["source_ids"] = ["a", "b"]
            assert "b" in ready
            assert ("a" in run["deferred"]) != ("a" in ready)
        return True

    def poll():
        worker.synchronize("uri", tmp_path, known, apply, history_path=path)

    poll()
    assert calls == [b, compare]
    runs[other] = _item("d")
    poll()
    assert calls == [b, compare, other]
    runs[a]["review_selected"] = True
    poll()
    poll()
    assert calls == [b, compare, other, a, compare]


def test_validation_index_collects_only_linked_runs_in_one_pass():
    from unittest.mock import MagicMock

    from scripts.review.import_validation import validation_index

    fo = MagicMock()
    fo.list_datasets.return_value = ["eval_mix-f1"]
    fo.dataset_exists.side_effect = lambda name: name == "eval_mix-f1"
    dataset = fo.load_dataset.return_value
    dataset.distinct.return_value = ["val"]
    dataset.count.return_value = 1
    dataset.info = {
        "uid": "mix", "split": "val", "split_digest": "abc",
        "evaluations": {
            "a": {"run_id": "a", "mlflow_run_id": "first", "views": {"all": "A"}},
            "b": {"run_id": "b", "mlflow_run_id": "pending", "views": {"all": "B"}},
        },
        "comparisons": {
            "c": {"run_id": "c", "mlflow_run_id": "both", "views": {"improved": "A vs B"}},
        },
        "review_filters": {"a": [1], "c": [1]},
    }
    registered = set()
    entries = validation_index(fo, automatic=True, registered=registered)
    fo.load_dataset.assert_called_once_with("eval_mix-f1")
    assert entries["mix"]["views"] == {"a": "A", "c": "A vs B"}
    assert registered == {"first", "both"}
    assert "views" not in validation_index(fo)["mix"]


def test_validation_labels_use_annotation_ids_even_if_order_differs():
    features = _load("features")
    target = SimpleNamespace(
        images={7: {"width": 100, "height": 50}},
        annotations={7: {1: [0, 0, 10, 10], 2: [10, 10, 20, 20]}},
    )
    boxes = [{"ann_id": 2, "bounding_box": [.1, .2, .2, .4]},
             {"ann_id": 1, "bounding_box": [0, 0, .1, .2]}]
    sample = {"ground_truth": {"detections": boxes}}
    patches = features.patch_sample(sample, target, 7, [], ({}, {}), True)
    assert patches["ground_truth.detections.0.coco_id"] == 2
    assert patches["ground_truth.detections.1.coco_id"] == 1
    assert "source_media_type" in features.IMAGE_FIELDS and "media_type" not in features.IMAGE_FIELDS


def test_validation_release_chooses_only_a_verified_source_or_processed_images(tmp_path):
    from scripts.review.validation_rows import validation_images

    from utils.file_io import sha256_file

    raw, source = tmp_path / "processed/raw", tmp_path / "raw"
    folder = raw / "new-people"
    folder.mkdir(parents=True)
    metadata = folder / "metadata.yaml"
    metadata.write_text("image_root: data/raw\n")
    release = {"canonical_name": folder.name, "metadata_sha256": sha256_file(metadata)}
    assert validation_images(release, raw, source) == source
    metadata.write_text("image_root: /some/old/location\n")
    with pytest.raises(ValueError, match="Different dataset metadata"):
        validation_images(release, raw, source)
    release["metadata_sha256"] = sha256_file(metadata)
    assert validation_images(release, raw, source) == folder / "images"
