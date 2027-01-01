"""FiftyOne links only change the generated part of a verified MLflow Run."""

import io
import json
from types import SimpleNamespace

import pytest

from tracking import review_links
from tracking.mlflow_views import _description
from tracking.review_links import HEADER, NOTE, SEPARATOR, menu, sync_menu, with_menu
from tracking.run_identity import review_prefix


def test_same_model_and_cross_model_labels():
    model = "rfdetr-s.a36bda31.epoch50"
    assert review_prefix(model) == "rfdetr-s · epoch50"
    assert review_prefix(model, "rfdetr-s.a36bda31.epoch100") == "rfdetr-s · epoch50 vs epoch100"
    assert review_prefix(model, "dfine-s.pretrained") == "rfdetr-s epoch50 vs dfine-s pretrained"
    assert review_prefix("custom.label") == "custom · label"


def test_publish_keeps_review_links_and_user_text(monkeypatch):
    monkeypatch.setenv("FIFTYONE_PUBLIC_URL", "https://example.org/review/")
    line = menu("a b", {"improved": "a-vs-b-improved"})
    assert "https://example.org/review/datasets/a%20b?view=a-vs-b-improved" in line
    assert "악화" not in line
    user = "\n\n메모\n\n---\n\n다음 실험"
    note = HEADER + "menu\n\n- 입력 A" + SEPARATOR + user
    updated = with_menu(note, line)
    assert with_menu(updated, line) == updated
    assert with_menu(updated, "") == note
    record = {"kind": "compare", "mlflow": {"experiment_id": "1", "run_id": "2"}}
    new, _ = _description(updated, record, "#/", set(), [], log_artifacts=True)
    assert new.startswith(HEADER + line + "\n\n")
    assert new.count(line) == 1 and new.endswith(SEPARATOR + user)
    with pytest.raises(ValueError, match="자동 구간"):
        with_menu(user, line)
    with pytest.raises(ValueError, match="길이"):
        with_menu(note + "x" * 7999, line)
    monkeypatch.setenv("FIFTYONE_PUBLIC_URL", "https://user:pass@example.org")
    with pytest.raises(ValueError, match="공개 주소"):
        menu("data", {"all": "my-view"})


def test_backlink_preserves_notes_and_updates_only_once():
    version = {"run_name": "stamp"}
    memo = "메모\nRun ID 123"
    old = review_links.view_description(memo, version, "old", "http://host/1")
    new = review_links.view_description(old, version, "new", "http://host/2")
    assert "old" not in new and new.endswith(memo)
    assert review_links.view_description(new, version, "new", "http://host/2") == new


@pytest.mark.parametrize(("group", "kind", "view"), [
    ("evaluations", "eval", "rfdetr-s · epoch50 · FP"),
    ("comparisons", "compare", "rfdetr-s · epoch50 vs epoch100 · improved"),
])
def test_toolbar_link_requires_the_current_verified_view(monkeypatch, group, kind, view):
    monkeypatch.setenv("MLFLOW_PUBLIC_URL", "https://lab.example.org/mlflow/")
    mid = "ab" * 16
    version = {
        "mlflow_run_id": mid, "run_id": "uid", "run_name": "stamp", "views": {"key": view},
    }
    url = f"https://lab.example.org/mlflow/#/experiments/12/runs/{mid}"
    description = review_links.view_description("검수 메모", version, "title", url)
    saved = {view: {"description": description}}
    dataset = SimpleNamespace(info={group: {"run": version}}, get_saved_view_info=saved.__getitem__)
    info = {"run_id": mid, "experiment_id": "12", "lifecycle_stage": "active", "status": "FINISHED"}
    tags = {"kind": kind, "local.run_id": "uid"}

    def request(address, timeout):
        assert address == f"http://mlflow:5000/api/2.0/mlflow/runs/get?run_id={mid}"
        data = {"tags": [{"key": k, "value": v} for k, v in tags.items()]}
        return io.BytesIO(json.dumps({"run": {"info": info, "data": data}}).encode())

    monkeypatch.setattr(review_links, "urlopen", request)

    def resolve(name=view):
        return review_links.saved_view_url("http://mlflow:5000", dataset, name)

    expected = ["a.best"]
    if kind == "eval":
        version["model"] = expected[0]
    else:
        expected.append("a.best100")
        version["sources"] = {
            "run_a": {"model_id": expected[0]}, "run_b": {"model_id": expected[1]},
        }
    assert resolve() == url
    assert review_links.saved_view_details("http://mlflow:5000", dataset, view)["model_ids"] == expected
    assert saved[view]["description"] == description
    assert resolve("val") is None
    assert resolve(None) is None
    for wrong in ("https://untrusted.example/", url.replace("/12/", "/13/"), url + "?other"):
        saved[view]["description"] = description.replace(url, wrong) + "\n" + url
        assert resolve() is None
    saved[view]["description"] = description
    tags["experiment.status"] = "invalid"
    assert resolve() is None
    tags.pop("experiment.status")
    info["lifecycle_stage"] = "deleted"
    assert resolve() is None
    info["lifecycle_stage"] = "active"
    tags["local.run_id"] = "other"
    assert resolve() is None
    tags["local.run_id"] = "uid"
    dataset.info[group]["duplicate"] = version
    assert resolve() is None
    dataset.info[group].pop("duplicate")

    def unavailable(*args, **kwargs):
        raise TimeoutError("MLflow unavailable")

    monkeypatch.setattr(review_links, "urlopen", unavailable)
    assert resolve() is None
    monkeypatch.setattr(review_links, "urlopen", request)
    saved.clear()
    assert resolve() is None


def test_only_matching_runs_receive_links(monkeypatch):
    version = {"mlflow_run_id": "mid", "run_id": "uid"}
    info = {"run_id": "mid", "experiment_id": "1", "lifecycle_stage": "active", "status": "FINISHED"}
    tags = {"kind": "eval", "local.run_id": "uid", NOTE: HEADER + "links" + SEPARATOR}
    sent = []

    def request(url, timeout):
        if isinstance(url, str):
            data = {"tags": [{"key": k, "value": v} for k, v in tags.items()]}
            return io.BytesIO(json.dumps({"run": {"info": info, "data": data}}).encode())
        payload = json.loads(url.data)
        sent.append(payload)
        tags[NOTE] = payload["value"]
        return io.BytesIO(b"{}")

    monkeypatch.setattr(review_links, "urlopen", request)
    args = ("http://mlflow:5000", version, "eval", "1", menu("data", {"fp": "model-fp"}))
    with pytest.raises(ValueError, match="MLflow Run"):
        sync_menu("http://mlflow:5000", version, "eval", "2", args[-1])
    assert sync_menu(*args)
    assert not sync_menu(*args)
    tags["local.run_id"] = "other"
    with pytest.raises(ValueError, match="MLflow Run"):
        sync_menu(*args)
    assert sent == [{"key": NOTE, "run_id": "mid", "value": tags[NOTE]}]


@pytest.mark.parametrize("kind, prefix, coco", [
    ("eval", "eval/val", "eval/val"), ("compare", "delta", "delta/coco"),
])
def test_toolbar_uses_only_current_run_fixed_metrics(kind, prefix, coco):
    details = review_links._metrics([
        {"key": f"{coco}/AP50-95", "value": 0.35},
        {"key": f"{coco}/AP50", "value": float("nan")},
        {"key": f"{prefix}/fixed/f1", "value": 0.75},
        {"key": f"{prefix}/fixed/fp", "value": 0},
        {"key": f"{prefix}/best/f1", "value": 0.95},
        {"key": "eval/test/fixed/recall", "value": 0.9},
    ], kind, "val")
    assert details == {"map": 0.35, "f1": 0.75, "fp": 0}


def test_case_menu_preserves_researcher_notes_and_only_lists_available_cases():
    labels = menu("mix", {"fn_heavy": "model-fn-heavy", "negative_fp": "model-negative-fp"})
    assert "미검출 다수" in labels and "배경 오검출" in labels and "오검출 다수" not in labels
    assert "?view=model-negative-fp" in labels
    old = HEADER + menu("mix", {"all": "model-all"}) + "\n\nlinks" + SEPARATOR + "\n\nKeep me"
    result = with_menu(old, labels)
    assert result.endswith("\n\nKeep me") and result.count("**FiftyOne**") == 1
    assert with_menu(result, labels) == result


def test_pending_selection_preserves_notes_then_links_one_verified_run(monkeypatch):
    old = menu("previous", {"all": "unavailable"})
    memo = "\n\n연구자 메모와 [참고 링크](https://example.org)"
    note = HEADER + "[실행 목록](index)" + SEPARATOR + memo
    tags = {NOTE: with_menu(note, old), "kind": "eval", "local.run_id": "uid"}
    sent = []

    def verify(uri, version, kind, timeout):
        assert version == {"mlflow_run_id": "mid", "run_id": "uid"}
        return "1", tags, []

    def write(uri, mid, key, value):
        sent.append(key)
        tags[key] = value
        return True

    monkeypatch.setattr(review_links, "_verified_run", verify)
    monkeypatch.setattr(review_links, "_set_tag", write)
    item = {"local_id": "uid", "kind": "eval", "experiment_id": "1"}
    review_links.sync_status("uri", "mid", item, "pending_selection")
    assert "fiftyone.review" in tags[NOTE] and "unavailable" not in tags[NOTE]
    assert with_menu(tags[NOTE], "") == note
    review_links.sync_status("uri", "mid", item, "pending_selection")
    assert sent == [NOTE, "fiftyone.status"]
    with pytest.raises(ValueError, match="No verified"):
        review_links.sync_status("uri", "mid", item, "linked")
    tags["fiftyone.review"] = "true"
    new = menu("eval_people", {"all": "model-best-all"})
    tags[NOTE] = with_menu(tags[NOTE], new)
    review_links.sync_status("uri", "mid", item, "linked")
    assert tags["fiftyone.status"] == "linked" and tags[NOTE] == with_menu(note, new)
    review_links.sync_status("uri", "mid", item, "pending_selection")
    assert tags["fiftyone.status"] == "linked"
