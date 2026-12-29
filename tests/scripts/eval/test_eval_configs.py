"""추론·평가 설정과 실행 경로를 검증한다."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from eval import qualitative
from eval.comparison import compare_runs
from infer import models
from infer.schema import Detection, ImagePrediction
from utils.file_io import read_csv, read_yaml, sha256_file, write_yaml
from workflows.detection import run_evaluation_job, run_inference_job

ROOT = Path(__file__).resolve().parents[3]


def test_hydra_configs_compose():
    with initialize_config_dir(config_dir=str(ROOT / "configs/prep"), version_base=None):
        v_cfg = compose(config_name="validate_dataset")
        assert v_cfg.dataset == "multisource-person-long640-filtered-s2-v1"
        assert v_cfg.output_dir == f"outputs/fiftyone/audit/val/{v_cfg.dataset}"
        legacy = compose(config_name="validate_dataset", overrides=["dataset=detect-person-all-640-2split-v2"])
        assert legacy.dataset_dir == "data/processed/full/detect-person-all-640-2split-v2"
        m_cfg = compose(config_name="build_metadata")
        assert m_cfg.enrich_raw_meta is True
        assert v_cfg.splits == m_cfg.splits == ["train", "val"]

    with initialize_config_dir(config_dir=str(ROOT / "configs/infer"), version_base=None):
        i_cfg = compose(config_name="inference")
        assert i_cfg.tracking.kind == "mlflow" and i_cfg.tracking.log_artifacts
        assert i_cfg.inference.imgsz == 640
        assert i_cfg.inference.iou == 0.6
        assert i_cfg.output_root == "outputs/workspace/detect"

    with initialize_config_dir(config_dir=str(ROOT / "configs/eval"), version_base=None):
        e_cfg = compose(config_name="evaluate")
        for key in read_yaml(ROOT / "configs/detection.yaml"):
            if key != "hydra":
                assert e_cfg[key] == i_cfg[key]
        assert e_cfg.eval.conf_fixed == 0.25
        assert e_cfg.eval.iou_match == 0.50
        assert e_cfg.output_root == i_cfg.output_root
        assert e_cfg.dataset == v_cfg.dataset == m_cfg.dataset
        assert e_cfg.tracking.experiment is None
        assert e_cfg.tracking.log_predictions is True
        c_cfg = compose(config_name="compare")
        assert c_cfg.output_root == "outputs/workspace/detect"
        assert c_cfg.task == "detect" and c_cfg.kind == "compare"
        assert c_cfg.tracking.log_artifacts is True
        assert c_cfg.dataset.split == "val" and c_cfg.evaluation.confidence_threshold == 0.25
        assert c_cfg.comparison.aggregate_metric == "map50_95"
        assert c_cfg.comparison.sample_metric == "f1"


@pytest.mark.parametrize("split", ["val", "test"])
def test_fresh_and_reused_predictions_have_same_metrics(tmp_path, monkeypatch, split):
    (tmp_path / "images").mkdir()
    (tmp_path / "annotations").mkdir()
    Image.new("RGB", (32, 32)).save(tmp_path / "images/a.jpg")
    doc = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 32, "height": 32}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [2, 3, 10, 10],
                "area": 100,
                "iscrowd": 0,
            }
        ],
        "categories": [{"id": 1, "name": "person"}],
    }
    (tmp_path / "annotations" / f"{split}.json").write_text(json.dumps(doc))
    # 두 unknown은 비교 근거가 될 수 없다. 명시적 데이터 버전과 분할안을 둔다.
    write_yaml(tmp_path / "splits.yaml", {"splits": {split: ["a.jpg"]}})
    write_yaml(tmp_path / "metadata.yaml", {"splits_file": str(tmp_path / "splits.yaml")})
    write_yaml(tmp_path.with_suffix(".dvc"), {"outs": [{"md5": "a" * 32 + ".dir"}]})
    with initialize_config_dir(config_dir=str(ROOT / "configs/eval"), version_base=None):
        cfg = compose(
            config_name="evaluate",
            overrides=[
                "model_id=yolo9-s.pretrained",
                "device=cpu",
                "latency.enabled=false",
                "tracking.kind=none",
                "metadata_dir=null",
                "eval.qualitative_cases_per_type=0",
                f"dataset_dir={tmp_path}",
                f"output_root={tmp_path}/runs",
            ],
        )
        config = OmegaConf.to_container(cfg, resolve=True)
    config["split"] = split
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"test")
    entry = read_yaml(ROOT / config["registry"])["models"][config["model_id"]]
    entry.update(weights=str(weights), weights_sha256=sha256_file(weights))
    config["registry"] = str(tmp_path / "models.yaml")
    write_yaml(tmp_path / "models.yaml", {"models": {config["model_id"]: entry}})

    detector = Mock(device="cpu", model_id=config["model_id"])
    detector.predict.return_value = [
        ImagePrediction(1, "a.jpg", 32, 32, detector.model_id, [Detection(1, [2, 3, 10, 10], 0.9)])
    ]
    load = Mock(return_value=detector)
    monkeypatch.setattr(models, "load", load)

    if split == "test":
        with pytest.raises(ValueError, match="override_best_conf"):
            run_evaluation_job(config, tmp_path)
        config["eval"]["override_best_conf"] = 0.35
        with pytest.raises(FileNotFoundError, match="val.json"):
            run_evaluation_job({**config, "latency": {"enabled": True}}, tmp_path)
        load.assert_not_called()
        assert not (tmp_path / "runs").exists()

    predicted = run_inference_job(config, tmp_path)
    prediction = json.loads((predicted / "run.json").read_text())
    assert prediction["status"] == "completed"
    assert prediction["kind"] == "infer"
    assert prediction["experiment_name"].endswith("_infer")
    assert predicted.parent == tmp_path / "runs"
    assert prediction["source_model"]["type"] == "external"
    assert len(prediction["source_model"]["sha256"]) == 64
    assert prediction["annotation_sha256"]
    assert (predicted / "log.txt").is_file()
    with pytest.raises(ValueError, match="데이터셋이 다릅니다"):
        run_evaluation_job(
            {**config, "run_dir": str(predicted), "dataset_dir": str(tmp_path / "other")}, tmp_path
        )
    assert json.loads((predicted / "run.json").read_text()) == prediction
    assert prediction["model_id"] == config["model_id"]
    assert prediction["inference"]["device"] == "cpu"
    assert prediction["predictions_sha256"]
    pred_file = predicted / "predictions.json"
    original = pred_file.read_bytes()
    render = Mock()
    monkeypatch.setattr(qualitative, "write_cases", render)
    review = {**config["eval"], "qualitative_cases_per_type": 1}
    if split == "test":
        # 기존 예측의 실제 분할은 설정의 기본값보다 우선한다.
        before = {p: p.read_bytes() for p in predicted.rglob("*") if p.is_file()}
        with pytest.raises(ValueError, match="override_best_conf"):
            run_evaluation_job(
                {
                    **config,
                    "split": "val",
                    "run_dir": str(predicted),
                    "eval": {**review, "override_best_conf": None},
                },
                tmp_path,
            )
        assert before == {p: p.read_bytes() for p in predicted.rglob("*") if p.is_file()}
    reused = run_evaluation_job({**config, "run_dir": str(predicted), "eval": review}, tmp_path)
    render.assert_called_once()
    rows, matches = render.call_args.args[:2]
    assert rows[0]["file_name"] == "a.jpg"
    assert rows[0]["image_id"] == matches[0]["image_id"] == 1
    assert reused != predicted
    evaluation = json.loads((reused / "run.json").read_text())
    assert evaluation["run_id"] != prediction["run_id"]
    assert evaluation["source_prediction_run_id"] == prediction["run_id"]
    assert evaluation["kind"] == "eval"
    assert evaluation["experiment_name"] == prediction["experiment_name"].removesuffix(
        "_infer"
    ) + "_baseline-eval"
    assert json.loads((predicted / "run.json").read_text()) == prediction
    assert not (predicted / "metrics.json").exists()
    assert evaluation["status"] == "completed"
    assert evaluation["predictions_sha256"] == prediction["predictions_sha256"]
    assert pred_file.read_bytes() == original
    load.assert_called_once()
    detector.predict.assert_called_once()

    fresh = run_evaluation_job(config, tmp_path)
    render.assert_called_once()
    assert fresh != reused
    fresh_record = json.loads((fresh / "run.json").read_text())
    assert fresh_record["experiment_name"] == evaluation["experiment_name"]
    assert fresh.parent == predicted.parent
    assert (fresh / "log.txt").is_file()
    assert not (fresh / "metrics").exists()
    assert evaluation["mlflow_run_name"] == reused.name
    assert detector.predict.call_count == 2
    fresh_metrics = json.loads((fresh / "metrics.json").read_text())
    reused_metrics = json.loads((reused / "metrics.json").read_text())
    assert fresh_metrics["fixed"]["tp"] == 1
    for metrics in (fresh_metrics, reused_metrics):
        if split == "test":
            assert metrics["best_conf"]["source"] == "val_fixed"
            assert metrics["best_conf"]["conf"] == 0.35
        else:
            assert metrics["best_conf"]["source"] == "sweep_max_f1"
    for key in ("fixed", "coco"):
        assert fresh_metrics[key] == reused_metrics[key]

    out = compare_runs(
        reused, fresh, dataset_dir=tmp_path, output_root=tmp_path / "compare",
        max_improved=0, max_degraded=0,
    )
    comparison = json.loads((out / "metrics.json").read_text())
    rec = json.loads((out / "run.json").read_text())
    assert rec["kind"] == "compare" and rec["status"] == "completed"
    assert rec["experiment_name"] == prediction["experiment_name"].removesuffix("_infer") + "_compare"
    assert rec["splits"] == [split] and rec["run_name"] == out.name
    assert rec["source_models"]["run_a"]["evaluation_run_id"] == evaluation["run_id"]
    assert rec["source_models"]["run_b"]["sha256"] == sha256_file(weights)
    assert (out / "log.txt").is_file() and (out / ".hydra/config.yaml").is_file()
    assert (out / ".hydra/overrides.yaml").is_file()
    assert read_csv(out / "comparison.csv")[0]["category"] == "unchanged"
    assert not (out / "predictions.json").exists()
    assert detector.predict.call_count == 2
    assert comparison["conditions_matched"] is True
    assert "latency" not in comparison
    assert comparison["latency_skip_reason"]
    assert comparison["fixed"]["tp"]["delta"] == 0

    # 사례를 고르려면 정답 파일이 있어야 한다. 없으면 조용히 건너뛰지 않는다.
    with pytest.raises(FileNotFoundError, match="정답 파일"):
        compare_runs(
            reused, fresh, dataset_dir=tmp_path / "missing", output_root=tmp_path / "compare2",
            max_improved=1, max_degraded=0,
        )
    assert not (tmp_path / "compare2").exists()
    kwargs = {"dataset_dir": tmp_path, "output_root": tmp_path / "compare"}
    with pytest.raises(ValueError, match="서로 다른"):
        compare_runs(fresh, fresh, **kwargs)
    with pytest.raises(ValueError, match="평가 Run"):
        compare_runs(predicted, fresh, **kwargs)
    with pytest.raises(ValueError, match="설정 불일치"):
        compare_runs(reused, fresh, conf_fixed=0.5, **kwargs)
    with pytest.raises(ValueError, match="분할"):
        compare_runs(reused, fresh, split="test" if split == "val" else "val", **kwargs)
    source = reused / "run.json"
    for key, changed in (("class_map", {"1": 1}), ("protocol", {"evaluator": "other"})):
        source.write_text(json.dumps({**evaluation, key: changed}))
        with pytest.raises(ValueError, match=key):
            compare_runs(reused, fresh, **kwargs)
    source.write_text(json.dumps(evaluation))
    for path, message in (
        (weights, "체크포인트"), (tmp_path / "annotations" / f"{split}.json", "정답 파일"),
        (fresh / "metrics.json", "평가 지표"), (fresh / "per_image.csv", "per_image"),
    ):
        saved = path.read_bytes()
        path.write_bytes(saved + b" ")
        with pytest.raises(ValueError, match=message):
            compare_runs(reused, fresh, **kwargs)
        path.write_bytes(saved)
    assert len(list((tmp_path / "compare").glob("*/run.json"))) == 1


def test_partial_inference_is_refused_before_evaluation_loads_model(tmp_path, monkeypatch):
    (tmp_path / "images").mkdir()
    (tmp_path / "annotations").mkdir()
    doc = {"images": [{"id": 1}, {"id": 2}]}
    (tmp_path / "annotations" / "val.json").write_text(json.dumps(doc), encoding="utf-8")
    with initialize_config_dir(config_dir=str(ROOT / "configs/eval"), version_base=None):
        cfg = compose(
            config_name="evaluate",
            overrides=[
                "tracking.kind=none",
                "inference.limit=1",
                f"dataset_dir={tmp_path}",
                f"output_root={tmp_path}/runs",
            ],
        )
    load = Mock()
    monkeypatch.setattr(models, "load", load)
    with pytest.raises(ValueError, match="inference.limit"):
        run_evaluation_job(OmegaConf.to_container(cfg, resolve=True), tmp_path)
    load.assert_not_called()
    assert not (tmp_path / "runs").exists()
