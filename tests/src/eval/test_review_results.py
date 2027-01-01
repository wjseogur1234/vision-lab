"""FiftyOne용 평가 결과 연결 검증."""

import ast
import json
import sys
from pathlib import Path

import pytest

from eval.metrics import evaluate_predictions
from eval.review_results import (
    allocate_views,
    case_selections,
    comparison_selections,
    evaluation_metadata,
    find_review_runs,
    matches_release,
    review_boxes,
    review_metrics,
    review_record,
    review_release,
    review_rows,
    view_identity,
)
from infer.schema import Detection, ImagePrediction, read_predictions_jsonl, write_predictions_jsonl
from tracking.provenance import short_sha256
from utils.file_io import sha256_file, write_csv, write_json

MODULE = Path(__file__).resolve().parents[3] / "src" / "eval" / "review_results.py"


def test_review_match_requires_full_evidence_for_existing_run(tmp_path):
    release = {
        "aliases": ["legacy"], "profile": "full", "status": "verified",
        "uid": "ds-1", "release_key": "full/aihub110-person/s2/v1",
        "canonical_name": "aihub110-person-s2-v1", "dataset_hash": "123456789abc",
        "dataset_digest": "a" * 64, "split_digests": {"val": "b" * 64},
    }
    path = tmp_path / "run.json"
    write_json(path, {"run_id": "one", "dataset": "legacy", "dataset_hash": release["dataset_hash"]})
    record = review_record(path)
    assert not matches_release(record, "legacy", release)
    row = {
        "run_id": "one", "uid": "ds-1", "status": "verified", "split": "val",
        "release_key": release["release_key"], "record_sha256": sha256_file(path),
        "split_digest": release["split_digests"]["val"],
    }
    index = tmp_path / "index.csv"
    write_csv(index, list(row), [row])
    checked = review_release(release, index)
    assert matches_release(record, "legacy", checked)
    path.write_bytes(path.read_bytes() + b" ")
    assert not matches_release(review_record(path), "legacy", checked)
    write_csv(index, list(row), [row, dict(row, split_digest="c" * 64)])
    with pytest.raises(ValueError, match="색인"):
        review_release(release, index)


def _image():
    return {"id": 1, "file_name": "a.jpg", "width": 640, "height": 360}


def _pred():
    return {
        "image_id": 1, "file_name": "a.jpg", "width": 640, "height": 360,
        "detections": [
            {"score": 0.1, "bbox": [0, 0, 1, 1]},
            {"score": 0.4, "bbox": [1, 2, 3, 4]},
            {"score": 0.9, "bbox": [5, 6, 7, 8]},
        ],
    }


def _match():
    return {
        "image_id": 1, "file_name": "a.jpg",
        "predictions": [
            {"result": "tp", "score": 0.9, "index": 2, "iou": 0.9, "ann_id": 9},
            {"result": "fp", "score": 0.4, "index": 1, "iou": 0.0, "ann_id": None},
        ],
        "missed": [{"ann_id": 10, "best_iou": 0.2}],
    }


GT = {9: [5, 6, 7, 9], 10: [22, 33, 44, 55]}


def test_review_boxes_use_raw_index_and_missed_annotation():
    pred = _pred()
    boxes = review_boxes(pred, _match(), _image(), GT)
    assert boxes["tp"] == [
        (pred["detections"][2]["bbox"], {"confidence": 0.9, "iou": 0.9, "prediction_index": 2, "coco_id": 9})
    ]
    assert boxes["fp"] == [
        (pred["detections"][1]["bbox"], {"confidence": 0.4, "iou": 0.0, "prediction_index": 1})
    ]
    assert boxes["fn"] == [(GT[10], {"coco_id": 10, "best_iou": 0.2})]


def _with_prediction(position=0, **changes):
    match = _match()
    match["predictions"][position] = {**match["predictions"][position], **changes}
    return match


@pytest.mark.parametrize(
    ("pred", "match", "image", "message"),
    [
        (_pred(), _match(), dict(_image(), file_name="b.jpg"), "Image mismatch"),
        (_pred(), _match(), dict(_image(), width=320), "Image size mismatch"),
        (_pred(), dict(_match(), missed=[]), _image(), "Missing ground truth"),
        (_pred(), _with_prediction(index=-1), _image(), "Invalid prediction index -1"),
        (_pred(), _with_prediction(index=3), _image(), "Invalid prediction index 3"),
        (_pred(), _with_prediction(1, index=2), _image(), "Invalid prediction index 2"),
        (_pred(), _with_prediction(score=0.8), _image(), "Prediction mismatch"),
        (_pred(), _with_prediction(result="tn"), _image(), "Prediction mismatch"),
        (_pred(), _with_prediction(ann_id=99), _image(), "Unknown or duplicate annotation"),
        (_pred(), _with_prediction(ann_id=10), _image(), "Unknown or duplicate annotation"),
    ],
)
def test_review_boxes_reject_inconsistent_records(pred, match, image, message):
    with pytest.raises(ValueError, match=message):
        review_boxes(pred, match, image, GT)


def _write_run(run: Path, predictions: list[dict], matches: list[dict]) -> dict:
    run.mkdir(exist_ok=True)
    for key, rows in (("predictions", predictions), ("matches", matches)):
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (run / f"{key}.jsonl").write_text(text, encoding="utf-8")
    return {
        "model_id": "m",
        "predictions_sha256": short_sha256(run / "predictions.jsonl"),
        "matches_sha256": short_sha256(run / "matches.jsonl"),
    }


@pytest.fixture
def stored_run(tmp_path):
    pred = {**_pred(), "model_id": "m"}
    second = {**pred, "image_id": 2, "file_name": "b.jpg", "detections": []}
    empty = {"image_id": 2, "file_name": "b.jpg", "predictions": [], "missed": []}
    images = {1: _image(), 2: {**_image(), "id": 2, "file_name": "b.jpg"}}
    return tmp_path / "run", [pred, second], [_match(), empty], images, {1: GT}


def test_review_rows_join_every_image(stored_run):
    run, predictions, matches, images, annotations = stored_run
    record = _write_run(run, predictions, matches)
    rows = dict(review_rows(run, record, images, annotations))
    assert rows.keys() == {1, 2}
    assert [len(rows[1][kind]) for kind in ("tp", "fp", "fn")] == [1, 1, 1]
    assert rows[2] == {"tp": [], "fp": [], "fn": []}


def _drop_last(rows):
    return rows[:-1]


def _duplicate_first(rows):
    return [rows[0], *rows]


@pytest.mark.parametrize(
    ("target", "change", "message"),
    [
        ("matches", _duplicate_first, "Duplicate match row"),
        ("matches", _drop_last, "incomplete split"),
        ("predictions", _drop_last, "incomplete predictions"),
        ("predictions", _duplicate_first, "Unknown or duplicate .*prediction image 1"),
        ("model", None, "unexpected model"),
    ],
)
def test_review_rows_reject_inconsistent_runs(stored_run, target, change, message):
    run, predictions, matches, images, annotations = stored_run
    if target == "matches":
        matches = change(matches)
    elif target == "predictions":
        predictions = change(predictions)
    else:
        predictions = [{**row, "model_id": "other"} for row in predictions]
    record = _write_run(run, predictions, matches)
    with pytest.raises(ValueError, match=message):
        list(review_rows(run, record, images, annotations))


@pytest.mark.parametrize("key", ["predictions", "matches"])
def test_review_rows_reject_changed_files(stored_run, key):
    run, predictions, matches, images, annotations = stored_run
    record = _write_run(run, predictions, matches)
    path = run / f"{key}.jsonl"
    path.write_text(path.read_text().replace('"a.jpg"', '"a.jpg" '), encoding="utf-8")
    with pytest.raises(ValueError, match=f"{key} checksum mismatch"):
        list(review_rows(run, record, images, annotations))


def test_review_rows_match_the_evaluator_output(tmp_path):
    """평가가 쓴 matches.jsonl의 index는 저장한 predictions.jsonl의 상자를 가리킨다."""
    coco = {
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 640, "height": 360},
            {"id": 2, "file_name": "b.jpg", "width": 640, "height": 360},
        ],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0},
            {"id": 11, "image_id": 1, "category_id": 1, "bbox": [100, 100, 40, 40], "area": 1600, "iscrowd": 0},
        ],
        "categories": [{"id": 1, "name": "person"}],
    }
    predictions = [
        ImagePrediction(
            image_id=1, file_name="a.jpg", width=640, height=360, model_id="m",
            # 점수 순서가 아니고, 같은 점수도 있다.
            detections=[
                Detection(1, [300, 300, 20, 20], 0.5),
                Detection(1, [10, 10, 20, 20], 0.9),
                Detection(1, [100, 100, 40, 40], 0.5),
                Detection(1, [500, 100, 30, 30], 0.1),
            ],
        ),
        ImagePrediction(
            image_id=2, file_name="b.jpg", width=640, height=360, model_id="m",
            detections=[Detection(1, [20, 20, 20, 20], 0.4)],
        ),
    ]
    run = tmp_path / "run"
    run.mkdir()
    write_predictions_jsonl(run / "predictions.jsonl", predictions)
    stored = read_predictions_jsonl(run / "predictions.jsonl")
    metrics, _, _ = evaluate_predictions(coco, stored, run, conditions={}, model_id="m")
    record = {
        "model_id": "m",
        "predictions_sha256": short_sha256(run / "predictions.jsonl"),
        "matches_sha256": short_sha256(run / "matches.jsonl"),
    }
    images = {image["id"]: image for image in coco["images"]}
    annotations = {1: {ann["id"]: ann["bbox"] for ann in coco["annotations"]}}

    rows = dict(review_rows(run, record, images, annotations))

    by_image = {pred.image_id: pred for pred in stored}
    for image_id, boxes in rows.items():
        for kind in ("tp", "fp"):
            for bbox, attrs in boxes[kind]:
                assert bbox == by_image[image_id].detections[attrs["prediction_index"]].bbox
    for kind in ("tp", "fp", "fn"):
        assert sum(len(boxes[kind]) for boxes in rows.values()) == metrics["fixed"][kind]


@pytest.mark.parametrize("module", [MODULE, MODULE.parents[1] / "tracking/run_identity.py"])
def test_review_modules_use_only_mounted_files_and_standard_library(module):
    """검수 컨테이너에 연결한 모듈의 의존성을 확인한다."""
    tree = ast.parse(module.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, "상대 import는 쓸 수 없습니다."
            names = [node.module]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        for name in names:
            if module == MODULE and name == "tracking.run_identity":
                continue
            assert name.split(".")[0] in sys.stdlib_module_names, name


def test_review_selection_checks_version_split_and_counts(tmp_path):
    dataset = "detect-person-110-100k-640-2split-v2"
    record = {
        "model": "dfine-s", "status": "completed", "role": "finetuned",
        "dataset": dataset, "split": "val", "annotation_sha256": "abc",
    }
    metrics = {
        "counts": {"images": 2}, "fixed": {"conf": 0.25, "iou": 0.50},
        "conditions": {"dataset": dataset, "split": "val"},
    }

    def create(name, **changes):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "run.json").write_text(json.dumps({**record, **changes}))
        (directory / "metrics.json").write_text(json.dumps(metrics))
        return directory

    create("run-022__old", dataset="detect-person-110-100k-640")
    create("run-023", status="predicted")
    create("run-024", split="train")
    create("run-025", annotation_sha256="other")
    create("run-026", experiment_status="invalid")
    assert not find_review_runs(tmp_path, dataset, "abc", 2)
    first = create("run-027__different-name")
    assert review_metrics(first, record, dataset, "abc", 2) == metrics["fixed"]
    assert review_metrics(first, dict(record, kind="compare"), dataset, "abc", 2) is None
    assert find_review_runs(tmp_path, dataset, "abc", 2) == {"dfine-s": first}
    with pytest.raises(ValueError, match="Inconsistent"):
        find_review_runs(tmp_path, dataset, "abc", 3)
    second = tmp_path / "dfine-s_data_eval" / "2026-11-30_17-27"
    (second / "metadata").mkdir(parents=True)
    (second / "evaluation").mkdir()
    (second / "metadata/run.json").write_text(json.dumps({**record, "id": "new-id"}))
    (second / "evaluation/metrics.json").write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="Multiple"):
        find_review_runs(tmp_path, dataset, "abc", 2)
    selected = find_review_runs(tmp_path, dataset, "abc", 2, ["new-id"])
    assert selected == {"dfine-s": second}
    with pytest.raises(ValueError, match="No matching"):
        find_review_runs(tmp_path, dataset, "abc", 2, ["run-022"])


def test_two_evaluations_of_one_model_use_different_fields(tmp_path):
    for kind, uid in (("train", "m0"), ("eval", "m1"), ("eval", "m2"), ("infer", "m3")):
        run = tmp_path / uid
        run.mkdir()
        record = {
            "run_id": uid, "schema_version": 2, "kind": kind, "role": "finetuned",
            "dataset": {"name": "people"}, "model": "m", "split": "val",
            "status": "completed", "annotation_sha256": "abc",
        }
        (run / "run.json").write_text(json.dumps(record))
        if kind == "eval":
            (run / "metrics.json").write_text(json.dumps({
                "counts": {"images": 1}, "fixed": {"conf": 0.25, "iou": 0.5},
                "conditions": {"dataset": "people", "split": "val"},
            }))
    assert set(find_review_runs(tmp_path, "people", "abc", 1)) == {"m1", "m2"}


def test_review_names_migrate_and_keep_collision_suffix():
    stamp = "2026-12-20-08-10-11-000000"
    names = {"all": "model · best · all", "fp": "model · best · FP"}
    entry = {
        "model": "model.best", "run_id": "local-uid", "mlflow_run_id": "abcde123" * 4,
        "run_name": stamp, "views": names,
    }
    old = {"all": "eval-" + stamp, "fp": f"eval-{stamp}-fp"}
    previous = {**entry, "views": old}

    def slug(name):
        return name.replace(" · ", "-").lower()

    assert allocate_views(entry, previous, old.values(), slug) == names
    occupied = ["model-best-fp"]
    second = allocate_views(entry, None, occupied, slug)
    assert second == {k: v + " · abcde123" for k, v in names.items()}
    assert allocate_views(entry, {**entry, "views": second}, [], slug) == second
    partial = [*occupied, second["all"]]
    assert allocate_views(entry, None, partial, slug, owned=lambda n: n == second["all"]) == second
    assert allocate_views(entry, None, partial, slug)["fp"].endswith("abcde123abcd")
    with pytest.raises(ValueError, match="run_id"):
        allocate_views(entry, {**previous, "run_id": "another"}, [], slug)
    with pytest.raises(ValueError, match="Unknown saved views"):
        allocate_views(entry, {**previous, "views": {"fp": "custom"}}, [], slug)


def test_review_view_names_use_checkpoint_and_keep_uuid_fields(tmp_path):
    run = tmp_path / "2026-12-20-08-10-11-000000"
    uid = "12345678-9abc-4000-8012-abcdef000000"
    record = {
        "run_id": uid, "run_name": run.name, "mlflow_run_name": run.name,
        "model_id": "yolo9_p2-s.04c4875f.best", "experiment_name": "custom experiment",
        "mlflow": {"run_id": "mlflow-id"},
        "predictions_sha256": "a", "matches_sha256": "b",
    }
    data = evaluation_metadata(run, record, {"conf": 0.25, "iou": 0.5})
    assert data["views"] == {
        "all": "yolo9_p2-s · best · all", "tp": "yolo9_p2-s · best · TP",
        "fp": "yolo9_p2-s · best · FP", "fn": "yolo9_p2-s · best · FN",
    }
    assert data["run_id"] == uid
    assert data["model"] == record["model_id"]
    assert data["mlflow_run_id"] == "mlflow-id"
    assert data["experiment_name"] == "custom experiment"
    assert data["prediction_field"] == "pred_12345678"
    assert data["missed_field"] == "eval_12345678_fn"
    assert view_identity(run, {"id": uid})["mlflow_run_id"] is None


@pytest.mark.parametrize("stamp", [
    "run-003", "2026-12-20-08-10-11-000", "2026-02-30-08-10-11-123456",
    "2026-12-20-08-10-11-123456_dfine-s", "2026-12-20-08-10-11-123456-tp",
])
def test_invalid_review_timestamps_do_not_create_display_names(tmp_path, stamp):
    with pytest.raises(ValueError, match="timestamp"):
        view_identity(tmp_path / stamp, {"id": "uuid", "run_name": stamp})


def test_mlflow_display_title_keeps_fiftyone_timestamp(tmp_path):
    from tracking.layout import mlflow_run_name

    stamp = "2026-12-23-14-00-50-718733"
    model = "yolox-s.ac01bdb4.best100"
    title = mlflow_run_name(stamp, model)
    assert title == "2026-12-23-14-00-50-718733 yolox-s-ac01bdb4-best100"
    row = {"id": "a", "run_name": stamp, "mlflow_run_name": title, "model_id": model}
    assert view_identity(tmp_path / stamp, row)["run_name"] == stamp
    legacy = {**row, "mlflow_run_name": "2026-12-23 yolox-s-ac01bdb4-best100"}
    assert view_identity(tmp_path / stamp, legacy)["run_name"] == stamp
    other = mlflow_run_name("2026-12-23-14-05-51-819918", model)
    with pytest.raises(ValueError, match="timestamp"):
        view_identity(tmp_path / stamp, {**row, "mlflow_run_name": other})
    with pytest.raises(ValueError, match="timestamp"):
        view_identity(tmp_path / stamp, {**row, "model_id": "another"})
    row.update(kind="compare", source_models={
        "run_a": {"model_id": "yolox-s.pretrained"}, "run_b": {"model_id": model},
    })
    row["mlflow_run_name"] = mlflow_run_name(stamp, "yolox-s.pretrained", model)
    assert row["mlflow_run_name"] == f"{stamp} yolox-s-pretrained vs yolox-s-ac01bdb4-best100"
    assert view_identity(tmp_path / stamp, row)["run_name"] == stamp


def test_mismatched_folder_or_mlflow_name_rejected(tmp_path):
    stamp = "2026-12-20-08-10-11-123456"
    different = "2026-12-20-08-10-11-654321"
    with pytest.raises(ValueError, match="timestamp"):
        view_identity(tmp_path / different, {"id": "a", "run_name": stamp})
    with pytest.raises(ValueError, match="timestamp"):
        view_identity(tmp_path / stamp, {"id": "a", "run_name": stamp, "mlflow_run_name": different})


def test_review_comparison_requires_both_imported_sources_and_valid_checksum(tmp_path):
    run = tmp_path / "2026-12-20-08-12-00-123456"
    run.mkdir()
    csv = run / "comparison.csv"
    csv.write_text("category,rank,image_id\nimproved,2,3\nimproved,1,8\ndegraded,,9\ndegraded,1,5\n")
    versions, sources = {}, {}
    for side, uid in (("run_a", "abcdefgh-1"), ("run_b", "ijklmnop-2")):
        common = {"matches_sha256": "abc", "predictions_sha256": "123"}
        sources[side] = {"evaluation_run_id": uid, "model_id": f"model-{side}", **common}
        versions["eval_" + uid[:8]] = {
            **common, "run_id": uid, "model": f"model-{side}", "mlflow_run_id": f"ml-{side}",
            "prediction_field": uid + "_pred", "missed_field": uid + "_fn",
        }
    write_json(run / "run.json", {
        "kind": "compare", "run_name": run.name, "run_id": "cmp-uuid",
        "experiment_name": "people_compare", "mlflow": {"run_id": "ml-cmp"},
        "source_models": sources, "status": "completed",
        "dataset": {"name": "people"}, "split": "val", "annotation_sha256": "aaa",
        "comparison_sha256": sha256_file(csv),
    })
    assert not list(comparison_selections(tmp_path, "people", "aaa", {}))
    [(meta, fields, groups)] = comparison_selections(tmp_path, "people", "aaa", versions)
    assert groups == {"improved": [8, 3], "degraded": [5]} and len(fields) == 4
    assert meta["views"] == {
        "improved": "model-run_a vs model-run_b · improved",
        "degraded": "model-run_a vs model-run_b · degraded",
    }
    assert meta["run_id"] == "cmp-uuid" and meta["mlflow_run_id"] == "ml-cmp"
    assert meta["experiment_name"] == "people_compare"
    assert meta["sources"]["run_a"] == {
        "evaluation_run_id": "abcdefgh-1", "model_id": "model-run_a", "mlflow_run_id": "ml-run_a",
    }
    versions["eval_abcdefgh"]["model"] = "wrong-model"
    with pytest.raises(ValueError, match="Different model"):
        list(comparison_selections(tmp_path, "people", "aaa", versions))
    versions["eval_abcdefgh"]["model"] = "model-run_a"
    csv.write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        list(comparison_selections(tmp_path, "people", "aaa", versions))


def test_cases_are_ordered_and_can_overlap_between_categories(tmp_path):
    images = {i: {"file_name": f"{i}.jpg"} for i in [2, 4]}
    assert case_selections(tmp_path, images) == {}
    table = tmp_path / "qualitative/cases.csv"
    table.parent.mkdir()
    header = "case_type,image_id,file_name,reason\n"
    row = "fp_heavy,4,4.jpg,fp=8\n"
    table.write_text(header + row + "negative_fp,4,4.jpg,fp=8\nfp_heavy,2,2.jpg,fp=1\n")
    assert case_selections(tmp_path, images) == {"fp_heavy": [4, 2], "negative_fp": [4]}
    for invalid in (row, "negative_fp,4,2.jpg\n", "low_iou_tp,8,8.jpg\n", "unknown,2,2.jpg\n"):
        table.write_text(header + row + invalid)
        with pytest.raises(ValueError):
            case_selections(tmp_path, images)


def test_case_upgrade_preserves_existing_urls_even_if_new_slug_is_taken():
    core = {"all": "m · all", "fp": "m · FP"}
    stamp = "2026-12-24-09-12-00-123456"
    entry = {"model": "m", "run_id": "12345678-9abc", "run_name": stamp, "views": core}
    new = {**entry, "split": "val", "views": {**core, "fp_heavy": "m · fp_heavy"}}
    reserved = [*core.values(), "m · fp_heavy"]
    allocated = allocate_views(new, entry, reserved, str.lower)
    assert allocated == {**core, "fp_heavy": "m · fp_heavy · 12345678"}
    previous = {**new, "views": allocated}
    assert allocate_views(new, previous, reserved + list(allocated.values()), str.lower) == allocated
    with pytest.raises(ValueError, match="Missing"):
        allocate_views(entry, previous, reserved, str.lower)


def test_review_split_is_bound_to_release_and_metric_conditions(tmp_path):
    run = tmp_path / "2026-12-24-09-12-00-123456"
    run.mkdir()
    release = {
        "profile": "full", "aliases": ["legacy"], "status": "verified", "uid": "uid",
        "release_key": "full/people", "canonical_name": "people", "dataset_digest": "digest",
        "split_digests": {"val": "val-digest", "test": "test-digest"},
    }
    item = {
        "uid": "uid", "release_key": "full/people", "dataset_digest": "digest",
        "split": "test", "split_digest": "test-digest",
    }
    write_json(run / "metrics.json", {
        "counts": {"images": 2}, "conditions": {"dataset": "people", "split": "test"},
        "fixed": {"conf": 0.25, "iou": 0.5},
    })
    record = {
        "dataset": "people", "split": "test", "dataset_inputs": {"evaluation": item},
        "metrics_sha256": sha256_file(run / "metrics.json"), "annotation_sha256": "ann",
        "model": "detector", "role": "finetuned", "kind": "eval", "status": "completed",
    }
    write_json(run / "run.json", record)
    assert not find_review_runs(tmp_path, "people", "ann", 2, release=release)
    assert find_review_runs(tmp_path, "people", "ann", 2, release=release, split="test")
    assert not matches_release(dict(record, split="val"), "people", release)
    item["split_digest"] = "wrong"
    assert not matches_release(record, "people", release)
