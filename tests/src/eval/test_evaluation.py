"""evaluation 패키지 단위·지표 정확성·스키마·MLflow 테스트 (TASK-02, 04, 06, 07, 08)."""

import json
from pathlib import Path
from unittest.mock import patch

import mlflow
import pytest
from PIL import Image

from eval.baseline import check_comparable, compare_metrics, load_registry
from eval.metrics import (
    compute_coco_metrics,
    compute_fixed_metrics,
    compute_sweeps,
    evaluate_predictions,
    match_image,
    safe_prf1,
)
from eval.qualitative import render_side_by_side_comparisons, select_and_render_cases
from eval.session import parse_sweep, run_evaluation_job
from eval.slices import compute_slices_delta, evaluate_slices
from eval.tracking import (
    build_description,
    build_evaluation_params,
    build_evaluation_tags,
    flatten_evaluation_metrics,
    log_evaluation_run,
    mark_run_invalid,
)
from infer.schema import Detection, ImagePrediction
from utils.file_io import read_csv, write_csv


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
    img_root = tmp_path / "imgs"
    img_root.mkdir()
    for img in coco["images"]:
        Image.new("RGB", (640, 360), (20, 30, 40)).save(img_root / img["file_name"], "JPEG")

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
    m_a, per_a, mat_a = evaluate_predictions(coco, preds, run_a, conditions=cond, model_id="m_a")
    assert (run_a / "metrics.json").is_file()
    assert (run_a / "confusion_matrix.csv").is_file()
    assert (run_a / "curves" / "pr_curve.png").is_file()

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

    cases = select_and_render_cases(
        coco, preds, per_a, mat_a, img_root, run_a / "qualitative", model_id="m_a", cases_per_type=2
    )
    assert (run_a / "qualitative" / "cases.csv").is_file()
    assert all(c["review_cause"] == "" for c in cases)

    # 비교 조건 불일치 거부 (EV-8)
    m_bad = json.loads(json.dumps(m_a))
    m_bad["conditions"]["imgsz"] = 512
    with pytest.raises(ValueError, match="평가 조건이 달라"):
        check_comparable(m_a, m_bad)

    # 동일 조건 비교 + slices_delta + side_by_side
    run_b = tmp_path / "run-002"
    preds_b = [
        preds[0],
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
    m_b, per_b, mat_b = evaluate_predictions(coco, preds_b, run_b, conditions=cond, model_id="m_b")
    evaluate_slices(
        coco, preds_b, per_b, meta_map, single_keys=("source", "weather", "presence"), composite_keys=(("weather", "time_of_day"),), output_csv=run_b / "slices.csv"
    )
    cmp_out = compare_metrics(run_a, run_b, m_a, m_b)
    assert cmp_out["fixed"]["fn"]["delta"] == -1
    assert cmp_out["fixed"]["fp"]["delta"] == -1

    delta_rows = compute_slices_delta(run_a / "slices.csv", run_b / "slices.csv", tmp_path / "slices_delta.csv")
    assert len(delta_rows) > 0

    sbs = render_side_by_side_comparisons(
        coco, preds, preds_b, per_a, per_b, mat_a, mat_b, img_root, tmp_path / "sbs", label_a="A", label_b="B"
    )
    assert len(sbs) >= 1


def test_mlflow_evaluation_logging_and_invalid_marking(tmp_path: Path):
    run_dir = tmp_path / "ev-001"
    run_dir.mkdir()
    (run_dir / "metrics.json").write_text("{}", encoding="utf-8")
    (run_dir / "config_diff.json").write_text('{"change_count": 0}\n', encoding="utf-8")
    (run_dir / "per_image.csv").write_text("image_id,tp\n1,1\n", encoding="utf-8")
    (run_dir / "predictions.jsonl").write_text("{}\n", encoding="utf-8")
    (run_dir / "matches.jsonl").write_text("{}\n", encoding="utf-8")
    qual_dir = run_dir / "qualitative"
    qual_dir.mkdir()
    (qual_dir / "cases.csv").write_text("case_type,image_id\nfn_heavy,1\n", encoding="utf-8")
    (qual_dir / "sample.jpg").write_bytes(b"fake-jpg")

    ds_dir = tmp_path / "data" / "processed" / "detect-person-all-640"
    ds_dir.mkdir(parents=True)

    record = {
        "id": "eval-uuid-1",
        "name": "ev-001",
        "mlflow_run_name": "ev-001__val__yolo9-s-pre__init__pretrained",
        "run_dir": "outputs/eval/ev-001",
        "model_id": "yolo9-s.pretrained",
        "model": "yolo9-s",
        "role": "initial_baseline",
        "weights": "weights/LibreYOLO9s.pt",
        "weights_sha256": "4ea4a3591c27",
        "class_map": {"0": 1},
        "train_run_dir": None,
        "train_mlflow_run_id": None,
        "logged_model_id": None,
        "dataset": "detect-person-all-640",
        "dataset_source": "101,110",
        "dataset_hash": "8ed478d6be04",
        "split": "val",
        "split_hash": "12ea96177138",
        "annotation_file": "data/processed/detect-person-all-640/annotations/val.json",
        "inference": {"imgsz": 640, "conf": 0.001, "iou": 0.6, "max_det": 300, "batch": 16, "device": "cpu"},
        "git_commit": "abc123",
        "git_branch": "feat/training",
        "git_dirty": "false",
        "libreyolo_version": "1.8.0",
    }
    desc = build_description(
        objective="기준 평가",
        hypothesis="없음",
        changes="없음",
        baseline_ref="없음",
    )
    tags = build_evaluation_tags(
        record,
        experiment_objective="baseline_eval",
        change_target="none",
        change_method="pretrained",
        baseline_run_id=None,
    )
    assert tags["experiment.type"] == "evaluation"
    assert tags["baseline.run_id"] == "none"
    assert tags["train.run_id"] == "none"
    assert tags["dataset.version"] == "detect-person-all-640@8ed478d6be04"
    assert tags["mlflow.source.git.commit"] == "abc123"

    params = build_evaluation_params(
        record, conf_fixed=0.25, iou_match=0.50, conf_sweep_spec="0.10:0.90:0.05", iou_sweep_spec="0.50:0.95:0.05"
    )
    metrics = {
        "coco": {"AP50-95": 0.30, "AP50": 0.55},
        "fixed": {"precision": 0.7, "recall": 0.6, "f1": 0.646, "tp": 60, "fp": 25, "fn": 40},
        "best_conf": {"conf": 0.30, "f1": 0.66, "precision": 0.72, "recall": 0.61},
        "negatives": {"images": 10, "fp_images": 2, "fp": 3},
    }
    flat = flatten_evaluation_metrics("val", metrics, {"mean_ms": 5.0, "p95_ms": 7.0})
    assert flat["eval/val/AP50-95"] == 0.30
    assert flat["eval/latency/p95_ms"] == 7.0

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    run_id = log_evaluation_run(
        tracking_uri=tracking_uri,
        experiment_name="person-detection/eval",
        run_dir=run_dir,
        record=record,
        metrics=metrics,
        latency={"mean_ms": 5.0, "p95_ms": 7.0},
        description=desc,
        tags=tags,
        params=params,
        log_artifacts=True,
        dataset_dir=ds_dir,
        register_model=True,
    )
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("person-detection/eval")
    assert exp.tags["mlflow.experimentKind"] == "custom_model_development"

    logged = client.get_run(run_id)
    assert logged.info.run_name == "ev-001__val__yolo9-s-pre__init__pretrained"
    assert logged.data.tags["experiment.status"] == "valid"
    assert logged.data.metrics["eval/val/AP50-95"] == 0.30

    # 5A Dataset 네이티브 입력 확인
    assert len(logged.inputs.dataset_inputs) == 1
    assert logged.inputs.dataset_inputs[0].dataset.name == "detect-person-all-640:val"

    # 6A External LoggedModel + Model Registry Alias 확인
    lm_id = record["logged_model_id"]
    assert lm_id and lm_id.startswith("m-")
    assert len(logged.inputs.model_inputs) == 1
    assert logged.inputs.model_inputs[0].model_id == lm_id
    lm = mlflow.get_logged_model(lm_id)
    assert any(m.key == "eval/val/AP50-95" and m.dataset_name == "detect-person-all-640:val" for m in lm.metrics)
    mv = client.get_model_version_by_alias("person-detector", "baseline-yolo9s")
    assert str(mv.version) == record["registry_version"]

    # 4A 경량 아티팩트 확인 (per_image.csv, sample.jpg, predictions/matches 제외)
    artifacts = {a.path for a in client.list_artifacts(run_id)}
    assert "metrics.json" in artifacts
    assert "config_diff.json" in artifacts
    assert "per_image.csv" not in artifacts
    assert "predictions.jsonl" not in artifacts
    assert "matches.jsonl" not in artifacts
    qual_artifacts = {a.path for a in client.list_artifacts(run_id, path="qualitative")}
    assert qual_artifacts == {"qualitative/cases.csv"}

    mark_run_invalid(tracking_uri, run_id, "테스트 무효화")
    updated = client.get_run(run_id)
    assert updated.data.tags["experiment.status"] == "invalid"
    assert "테스트 무효화" in updated.data.tags["mlflow.note.content"]


def test_project_model_registry_valid():
    current_best, specs = load_registry(Path("configs/eval/models.yaml"))
    assert current_best is None
    assert len(specs) == 10
    for model in specs.values():
        if model.role == "finetuned":
            baseline = specs[model.initial_baseline]
            assert baseline.role == "initial_baseline"
            assert baseline.model == model.model
    assert specs["yolo9_p2-s.init"].weights == Path("weights/baseline/v1/yolo9_p2-s.pt")
    assert specs["yolo9_p2-s.run-003.best"].logged_model_id == "m-49bf6dddfbdb468c9d8db454e4a4d722"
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
