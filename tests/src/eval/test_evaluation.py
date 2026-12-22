"""evaluation 패키지 단위·지표 정확성·스키마·MLflow 테스트 (TASK-02, 04, 06, 07, 08)."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from data.dataset_input import annotations_by_image
from eval.comparison import check_comparable, compare_metrics
from eval.detection_comparison import compare_images
from eval.inputs import index_predictions, read_run_predictions
from eval.metrics import (
    compute_coco_metrics,
    compute_fixed_metrics,
    compute_sweeps,
    evaluate_predictions,
    match_image,
    safe_prf1,
)
from eval.pipeline import parse_sweep, run_evaluation_job
from eval.qualitative import select_cases, write_cases
from eval.registry import load_registry, prediction_model_fields
from eval.slices import compute_slices_delta, evaluate_slices
from infer.schema import Detection, ImagePrediction, ModelSpec, write_predictions_jsonl
from tracking.eval import flatten_evaluation_metrics
from utils.file_io import read_csv, sha256_file, write_csv


def _sample_coco_and_preds():
    # 이미지 3장:
    # id=1: GT 2개 (small 20x20, medium 40x40) -> 예측 2개 (small TP 0.9, medium TP 0.6) + 1 FP 0.3
    # id=2: GT 1개 (small 15x15) -> 예측 0개 (FN 1)
    # id=3: GT 0개 (음성 이미지) -> 예측 1개 (FP 0.4)
    coco = {
        "images": [
            {"id": 1, "file_name": "img1.jpg", "width": 640, "height": 360},
            {"id": 2, "file_name": "img2.jpg", "width": 640, "height": 360},
            {"id": 3, "file_name": "img3.jpg", "width": 640, "height": 360},
        ],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0},
            {"id": 11, "image_id": 1, "category_id": 1, "bbox": [100, 100, 40, 40], "area": 1600, "iscrowd": 0},
            {"id": 12, "image_id": 2, "category_id": 1, "bbox": [50, 50, 15, 15], "area": 225, "iscrowd": 0},
        ],
        "categories": [{"id": 1, "name": "person"}],
    }
    preds = [
        ImagePrediction(
            image_id=1,
            file_name="img1.jpg",
            width=640,
            height=360,
            model_id="m_test",
            detections=[
                Detection(1, [10, 10, 20, 20], 0.9),
                Detection(1, [100, 100, 40, 40], 0.6),
                Detection(1, [300, 300, 20, 20], 0.3),
            ],
        ),
        ImagePrediction(image_id=2, file_name="img2.jpg", width=640, height=360, model_id="m_test", detections=[]),
        ImagePrediction(
            image_id=3,
            file_name="img3.jpg",
            width=640,
            height=360,
            model_id="m_test",
            detections=[Detection(1, [20, 20, 20, 20], 0.4)],
        ),
    ]
    return coco, preds


def test_safe_prf1_zero_denominators():
    assert safe_prf1(0, 0, 5) == (None, 0.0, None)
    assert safe_prf1(0, 3, 0) == (0.0, None, None)
    assert safe_prf1(0, 0, 0) == (None, None, None)
    assert safe_prf1(2, 2, 1) == (0.5, 0.666667, 0.571429)


def test_hand_computed_metrics_and_sweeps():
    coco, preds = _sample_coco_and_preds()
    fixed, negatives, per_image, matches = compute_fixed_metrics(
        coco, preds, conf_thres=0.25, iou_thres=0.50
    )
    # 손계산: TP=2, FP=2(img1 0.3 + img3 0.4), FN=1(img2)
    assert fixed["tp"] == 2
    assert fixed["fp"] == 2
    assert fixed["fn"] == 1
    assert fixed["precision"] == pytest.approx(0.5)
    assert fixed["recall"] == pytest.approx(2 / 3, abs=1e-5)
    assert fixed["recall_small"] == pytest.approx(0.5)
    assert fixed["recall_medium"] == pytest.approx(1.0)
    assert negatives == {"images": 1, "fp_images": 1, "fp": 1}
    assert len(per_image) == 3
    assert len(matches) == 3

    coco_m = compute_coco_metrics(coco, preds)
    assert coco_m["AP50"] is not None and 0.6 < coco_m["AP50"] <= 0.7
    assert coco_m["AP_large"] is None

    # conf=0.50에서는 FP 2개가 모두 걸러져 TP=2, FP=0, FN=1 -> F1=0.8 (최대)
    f1_rows, iou_rows, best = compute_sweeps(coco, preds, conf_fixed=0.25, iou_match=0.50)
    assert len(f1_rows) == 17
    assert len(iou_rows) == 10
    assert best["f1"] == pytest.approx(0.8)
    # tie-break: 0.45, 0.50, 0.55, 0.60 모두 F1=0.8 -> 낮은 conf(0.45) 선택
    assert best["conf"] == 0.45

    _, _, best_fixed = compute_sweeps(coco, preds, override_best_conf=0.35)
    assert best_fixed["conf"] == 0.35
    assert best_fixed["source"] == "val_fixed"


def test_coco_and_tracking_distinguish_zero_from_missing():
    coco, _ = _sample_coco_and_preds()
    missed = compute_coco_metrics(coco, [])
    no_gt = compute_coco_metrics(coco, [], image_ids_subset={3})

    assert len(missed) == 11
    assert missed["AP50"] == missed["AP_small"] == missed["AR_medium"] == 0.0
    assert missed["AP_large"] is None
    assert no_gt == dict.fromkeys(missed)
    logged = flatten_evaluation_metrics("val", {"coco": missed})
    assert logged["eval/val/AP50"] == 0.0
    assert "eval/val/AP_large" not in logged


def test_sweeps_match_each_threshold_pair_once():
    coco, preds = _sample_coco_and_preds()
    with patch("eval.metrics.match_image", wraps=match_image) as match:
        conf_rows, iou_rows, best = compute_sweeps(
            coco, preds, conf_grid=[0.25, 0.5], iou_grid=[0.5, 0.75], override_best_conf=0.25
        )

    # (0.25, 0.5)는 두 스윕과 검증 기준값에 모두 쓰인다.
    assert match.call_count == 3 * len(coco["images"])
    assert best == {**conf_rows[0], "source": "val_fixed"}
    assert best["fp"] == iou_rows[0]["fp"] == 2
    assert conf_rows[1]["fp"] == 0


def test_slice_delta_preserves_blank_rates_and_integer_counts(tmp_path: Path):
    a = {
        "slice_key": "weather",
        "slice_value": "rain",
        "images": 2,
        "gt": 2,
        "low_sample": "true",
        "recall": 0.0,
        "precision": None,
        "f1": None,
        "AP50": 0.0,
        "AP50-95": 0.0,
        "fn": 2,
        "fp": 0,
    }
    b = {**a, "recall": 0.5, "precision": 0.5, "f1": 0.5, "fn": 1, "fp": 1}
    write_csv(tmp_path / "a.csv", list(a), [a])
    write_csv(tmp_path / "b.csv", list(b), [b])
    out = tmp_path / "delta.csv"
    compute_slices_delta(tmp_path / "a.csv", tmp_path / "b.csv", out)
    (row,) = read_csv(out)
    assert row["precision_a"] == row["precision_delta"] == ""
    assert row["recall_delta"] == "0.5"
    assert row["AP50_delta"] == "0.0"
    assert row["fn_delta"] == "-1"
    assert row["fp_delta"] == "1"


def test_evaluate_slices_qualitative_and_compare(tmp_path: Path):
    coco, preds = _sample_coco_and_preds()
    cond = {
        "dataset": "ds",
        "dataset_hash": "abc",
        "split": "val",
        "split_hash": "def",
        "imgsz": 640,
        "conf": 0.001,
        "iou": 0.6,
        "max_det": 300,
    }
    run_a = tmp_path / "run-001"
    preds = [replace(pred, model_id="m_a") for pred in preds]
    with patch("eval.metrics.annotations_by_image", wraps=annotations_by_image) as group:
        m_a, per_a, mat_a = evaluate_predictions(
            coco, preds, run_a, conditions=cond, model_id="m_a"
        )
    group.assert_called_once_with(coco)
    assert (run_a / "metrics.json").is_file()
    artifacts = run_a / "artifacts"
    assert (artifacts / "confusion_matrix.csv").is_file()
    for name in ("confusion_matrix", "pr_curve", "f1_conf_curve", "iou_sweep"):
        assert (artifacts / "figures" / f"{name}.png").is_file()
        assert not (run_a / f"{name}.png").exists()
    for name in ("pr", "f1_conf", "iou_sweep"):
        assert (artifacts / "curves" / f"{name}.csv").is_file()
    assert not (run_a / "curves").exists()
    assert not (run_a / "confusion_matrix.csv").exists()

    meta_map = {
        "img1.jpg": {"source": "101", "weather": "sunny", "time_of_day": "day", "presence": "positive", "density": "multiple"},
        "img2.jpg": {"source": "110", "weather": "missing", "time_of_day": "missing", "presence": "positive", "density": "single"},
        "img3.jpg": {"source": "101", "weather": "rainy", "time_of_day": "dawn", "presence": "negative", "density": "none"},
    }
    slices_a = evaluate_slices(
        coco,
        preds,
        per_a,
        meta_map,
        single_keys=("source", "weather", "presence"),
        composite_keys=(("weather", "time_of_day"),),
        low_sample_threshold=50,
        output_csv=run_a / "slices.csv",
    )
    missing_weather = [r for r in slices_a if r["slice_key"] == "weather" and r["slice_value"] == "missing"]
    assert len(missing_weather) == 1
    assert missing_weather[0]["missing_share"] == pytest.approx(1 / 3, abs=1e-4)
    assert missing_weather[0]["low_sample"] == "true"

    cases = write_cases(per_a, mat_a, run_a / "qualitative", cases_per_type=2)
    assert (run_a / "qualitative" / "cases.csv").is_file()
    assert all(c["review_cause"] == "" for c in cases)
    assert cases and all(not c["image_path"] for c in cases)
    assert not list((run_a / "qualitative").rglob("*.jpg"))
    # 비교 조건 불일치 거부 (EV-8)
    m_bad = json.loads(json.dumps(m_a))
    m_bad["conditions"]["imgsz"] = 512
    with pytest.raises(ValueError, match="평가 조건이 달라"):
        check_comparable(m_a, m_bad)

    # 동일 조건 비교 + slices_delta + side_by_side
    run_b = tmp_path / "run-002"
    preds_b = [
        replace(preds[0], model_id="m_b"),
        ImagePrediction(
            image_id=2,
            file_name="img2.jpg",
            width=640,
            height=360,
            model_id="m_b",
            detections=[Detection(1, [50, 50, 15, 15], 0.8)],
        ),
        ImagePrediction(image_id=3, file_name="img3.jpg", width=640, height=360, model_id="m_b", detections=[]),
    ]
    m_b, per_b, _ = evaluate_predictions(coco, preds_b, run_b, conditions=cond, model_id="m_b")
    evaluate_slices(
        coco, preds_b, per_b, meta_map, single_keys=("source", "weather", "presence"), composite_keys=(("weather", "time_of_day"),), output_csv=run_b / "slices.csv"
    )
    cmp_out = compare_metrics(run_a, run_b, m_a, m_b)
    assert cmp_out["fixed"]["fn"]["delta"] == -1
    assert cmp_out["fixed"]["fp"]["delta"] == -1

    delta_rows = compute_slices_delta(run_a / "slices.csv", run_b / "slices.csv", tmp_path / "slices_delta.csv")
    assert len(delta_rows) > 0

    table = compare_images(per_a, per_b, max_improved=10, max_degraded=10)
    sbs = [row for row in table if row["rank"]]
    assert all(row["category"] == "improved" for row in sbs)
    assert not (tmp_path / "sbs").exists()
    assert {row["image_id"] for row in sbs} == {2, 3}


@pytest.mark.parametrize("value", [None, -0.1, 1.1, float("nan"), True])
def test_invalid_test_conf_preserves_output(tmp_path, value):
    output = tmp_path / "metrics"
    with pytest.raises(ValueError, match="override_best_conf"):
        evaluate_predictions(
            {}, [], output, conditions={"split": "test"}, model_id="m", override_best_conf=value
        )
    assert not output.exists()


@pytest.mark.parametrize(
    "key,other",
    [
        ("device", "cpu"),
        ("batch", 2),
        ("warmup", 1),
        ("images", 2),
        ("annotation_split", "test"),
        ("sample_sha256", "b" * 64),
    ],
)
def test_latency_comparison_requires_matching_conditions(tmp_path, key, other):
    metrics = {"conditions": {"split": "val"}, "fixed": {"fn": 3}}
    latency = {
        "device": "GPU", "batch": 1, "warmup": 0, "images": 1,
        "annotation_split": "val", "sample_sha256": "a" * 64,
        "mean_ms": 5.0, "p50_ms": 5.0, "p95_ms": 5.0,
    }

    def compare(second):
        return compare_metrics(
            tmp_path / "a", tmp_path / "b", metrics, metrics,
            latency_a=latency, latency_b=second,
        )

    matched = compare({**latency, "mean_ms": 7.0})
    assert matched["latency"]["mean_ms"]["delta"] == 2.0
    assert "latency_skip_reason" not in matched
    for second in ({**latency, key: other}, {k: v for k, v in latency.items() if k != key}):
        result = compare(second)
        assert "latency" not in result
        assert key in result["latency_skip_reason"]
        assert result["fixed"]["fn"]["delta"] == 0


def test_project_model_registry_valid():
    current_best, specs = load_registry(Path("configs/eval/models.yaml"))
    assert current_best is None
    assert len(specs) == 9
    assert "yolo9_p2-s.init" not in specs
    for model in specs.values():
        if model.role == "finetuned":
            assert model.train_run_dir is not None
            assert not model.train_run_dir.is_symlink()
            record = json.loads((model.train_run_dir / "run.json").read_text())
            assert model.model_id == f"{model.model}.{record['run_id'][:8]}.best"
            if model.model_id == "yolo9_p2-s.04c4875f.best":
                assert model.initial_baseline is None
                continue
            baseline = specs[model.initial_baseline]
            assert baseline.role == "initial_baseline"
            assert baseline.model == model.model
    assert specs["yolo9_p2-s.04c4875f.best"].logged_model_id == "m-49bf6dddfbdb468c9d8db454e4a4d722"
    assert specs["yolo9-s.pretrained"].role == "initial_baseline"
    for spec in specs.values():
        assert spec.weights.is_file()


def test_probability_sweep_includes_endpoint():
    cfg = {"conf_sweep_start": 0.1, "conf_sweep_end": 0.3, "conf_sweep_step": 0.1}
    assert parse_sweep(cfg, "conf") == ([0.1, 0.2, 0.3], "0.1:0.3:0.1")


@pytest.mark.parametrize("step", [0, -0.1, float("nan"), float("inf")])
def test_invalid_sweep_preserves_run(tmp_path, step):
    record = tmp_path / "run.json"
    record.write_text('{"status": "predicted"}')
    cfg = {
        "run_dir": str(tmp_path),
        "tracking": {"kind": "none"},
        "eval": {
            "conf_fixed": 0.25, "iou_match": 0.5,
            "conf_sweep_start": 0.1, "conf_sweep_end": 0.9, "conf_sweep_step": step,
        },
    }
    with pytest.raises(ValueError, match="스윕 간격"):
        run_evaluation_job(cfg, tmp_path)
    assert json.loads(record.read_text()) == {"status": "predicted"}
    assert not (tmp_path / "execution.log").exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("missing", "누락"),
        ("duplicate", "중복"),
        ("extra", "분할에 없는"),
        ("filename", "파일명 불일치"),
        ("mixed", "모델 불일치"),
    ],
)
def test_incomplete_or_inconsistent_predictions_stop_before_metrics(tmp_path, change, message):
    coco, preds = _sample_coco_and_preds()
    if change == "missing":
        preds.pop(1)  # 빈 탐지 목록도 반드시 한 행이 있어야 한다.
    elif change == "duplicate":
        preds[1] = preds[0]
    elif change == "extra":
        preds.append(replace(preds[0], image_id=4))
    elif change == "filename":
        preds[1] = replace(preds[1], file_name="wrong.jpg")
    else:
        preds[0] = replace(preds[0], model_id="other")

    out = tmp_path / "evaluation"
    with pytest.raises(ValueError, match=message):
        evaluate_predictions(coco, preds, out, conditions={}, model_id="m_test")
    assert not out.exists()


def test_prediction_index_accepts_unordered_empty_rows_and_rejects_duplicate_labels():
    coco, preds = _sample_coco_and_preds()
    index = index_predictions(coco, preds[::-1], model_id="m_test")
    assert index[2].detections == []
    coco["images"].append(coco["images"][0])
    with pytest.raises(ValueError, match="COCO.*중복"):
        index_predictions(coco, preds, model_id="m_test")


def test_saved_predictions_verify_hash_when_recorded(tmp_path):
    _, preds = _sample_coco_and_preds()
    path = tmp_path / "predictions.jsonl"
    write_predictions_jsonl(path, preds)
    record = {"predictions_sha256": sha256_file(path, 12)}
    assert read_run_predictions(tmp_path, record) == preds
    write_predictions_jsonl(path, preds[:-1])
    with pytest.raises(ValueError, match="해시 불일치"):
        read_run_predictions(tmp_path, record)
    assert read_run_predictions(tmp_path, {}) == preds[:-1]


def test_registry_reads_training_record_once_and_prefers_registered_model_id(tmp_path):
    spec = ModelSpec(
        model_id="model.ft", model="model", role="finetuned", weights=Path("best.pt"),
        weights_sha256="abc", class_map={0: 1}, train_run_dir=tmp_path,
    )
    training = {"mlflow_run_id": "run", "logged_model_id": "trained"}
    with patch("eval.registry.read_record", return_value=training) as read:
        fields = prediction_model_fields(spec)
        read.assert_called_once_with(tmp_path)
        assert fields["train_mlflow_run_id"] == "run"
        assert fields["logged_model_id"] == "trained"
        registered = replace(spec, logged_model_id="registered")
        assert prediction_model_fields(registered)["logged_model_id"] == "registered"


def _case_inputs():
    def row(image_id, name, *, gt, tp, fp, fn):
        return {
            "image_id": image_id,
            "file_name": name,
            "gt": gt,
            "pred": tp + fp,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "is_negative": "true" if gt == 0 else "false",
        }

    rows = [
        row(1, "a.jpg", gt=3, tp=1, fp=0, fn=2),
        row(2, "b.jpg", gt=1, tp=1, fp=2, fn=0),
        row(3, "c.jpg", gt=0, tp=0, fp=1, fn=0),
        row(4, "d.jpg", gt=2, tp=2, fp=0, fn=0),
    ]
    tp = {"result": "tp"}
    matches = [
        {"image_id": 1, "predictions": [{**tp, "iou": 0.9, "score": 0.8}]},
        {
            "image_id": 2,
            "predictions": [
                {**tp, "iou": 0.55, "score": 0.95},
                {"result": "fp", "iou": 0.1, "score": 0.2},
            ],
        },
        {"image_id": 3, "predictions": [{"result": "fp", "iou": 0.0, "score": 0.4}]},
        {
            "image_id": 4,
            "predictions": [{**tp, "iou": 0.7, "score": 0.3}, {**tp, "iou": 0.8, "score": 0.9}],
        },
    ]
    return rows, matches


def test_select_cases_orders_types_and_limits_each_without_images():
    rows, matches = _case_inputs()

    selections = select_cases(rows, matches, cases_per_type=2, seed=0)
    names = {case_type: [r["file_name"] for r, _ in items] for case_type, items in selections}
    reasons = {case_type: [reason for _, reason in items] for case_type, items in selections}

    assert list(names) == [
        "fn_heavy",
        "fp_heavy",
        "negative_fp",
        "low_iou_tp",
        "low_conf_tp",
        "tp_sample",
    ]
    assert names["fn_heavy"] == ["a.jpg"]
    assert names["fp_heavy"] == ["b.jpg", "c.jpg"]
    assert names["negative_fp"] == ["c.jpg"]
    assert names["low_iou_tp"] == ["b.jpg", "d.jpg"]
    assert reasons["low_iou_tp"] == ["min_iou=0.5500", "min_iou=0.7000"]
    assert names["low_conf_tp"] == ["d.jpg", "a.jpg"]
    # 정상 탐지 이미지가 1장뿐이라 TP가 있는 이미지 전체에서 뽑는다.
    assert len(names["tp_sample"]) == 2
    assert set(names["tp_sample"]) <= {"a.jpg", "b.jpg", "d.jpg"}
    assert select_cases(rows, matches, cases_per_type=2, seed=0) == selections


def test_select_cases_filters_rows_by_metadata_value():
    rows, matches = _case_inputs()
    metadata = {name: {"weather": "clear"} for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg")}
    metadata["a.jpg"]["weather"] = "rain"

    selections = select_cases(
        rows,
        matches,
        cases_per_type=2,
        metadata_by_file=metadata,
        filter_key="weather",
        filter_value="rain",
    )

    selected = {r["file_name"] for _, items in selections for r, _ in items}
    assert selected == {"a.jpg"}


def test_f1_ranking_separates_background_and_changed_objects():
    def item(idx, tp, fp, fn, matched=()):
        return {
            "image_id": idx, "file_name": f"{idx}.jpg", "gt": tp + fn, "tp": tp,
            "fp": fp, "fn": fn, "matched": set(matched),
        }

    a = [item(1, 3, 2, 2), item(2, 4, 0, 0), item(3, 1, 1, 1, [4]), item(4, 0, 1, 0)]
    b = [item(1, 5, 0, 0), item(2, 3, 1, 1), item(3, 1, 1, 1, [5]), item(4, 0, 0, 0)]
    rows = compare_images(a, b[::-1], max_improved=1, max_degraded=1)
    assert rows[0]["delta_f1"] == pytest.approx(0.4)
    assert rows[1]["delta_f1"] == pytest.approx(-0.25)
    assert rows[0]["rank"] == rows[1]["rank"] == 1
    assert rows[2]["category"] == "unchanged"
    assert rows[2]["lost_ids"] == [4] and rows[2]["gained_ids"] == [5]
    assert rows[3]["category"] == "improved" and rows[3]["rank"] is None
    assert rows[3]["delta_f1"] is None and rows[3]["delta_fp"] == -1
    with pytest.raises(ValueError, match="ID"):
        compare_images(a, b + [b[0]], max_improved=1, max_degraded=1)
