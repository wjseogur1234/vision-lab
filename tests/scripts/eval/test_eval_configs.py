"""추론·평가 설정과 실행 경로를 검증한다."""

import json
from pathlib import Path
from unittest.mock import Mock

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from eval import qualitative
from infer import models
from infer.schema import Detection, ImagePrediction
from utils.file_io import read_yaml
from workflows.detection import run_evaluation_job, run_inference_job

ROOT = Path(__file__).resolve().parents[3]


def test_hydra_configs_compose():
    with initialize_config_dir(config_dir=str(ROOT / "configs/prep"), version_base=None):
        v_cfg = compose(config_name="validate_dataset")
        assert v_cfg.dataset == "detect-person-all-640"
        assert v_cfg.output_dir == "outputs/runs/detect/eval/data/detect-person-all-640"
        m_cfg = compose(config_name="build_metadata")
        assert m_cfg.enrich_raw_meta is True

    with initialize_config_dir(config_dir=str(ROOT / "configs/infer"), version_base=None):
        i_cfg = compose(config_name="inference")
        assert i_cfg.inference.imgsz == 640
        assert i_cfg.inference.iou == 0.6
        assert i_cfg.output_root == "outputs/runs/detect/infer"

    with initialize_config_dir(config_dir=str(ROOT / "configs/eval"), version_base=None):
        e_cfg = compose(config_name="evaluate")
        for key in read_yaml(ROOT / "configs/detection.yaml"):
            assert e_cfg[key] == i_cfg[key]
        assert e_cfg.eval.conf_fixed == 0.25
        assert e_cfg.eval.iou_match == 0.50
        assert e_cfg.output_root == "outputs/runs/detect/eval"
        assert e_cfg.tracking.experiment == "person-detection/eval"
        c_cfg = compose(config_name="compare")
        assert c_cfg.output_root == "outputs/runs/detect/eval/compare"


def test_fresh_and_reused_predictions_have_same_metrics(tmp_path, monkeypatch):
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
    (tmp_path / "annotations/val.json").write_text(json.dumps(doc))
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

    detector = Mock(device="cpu", model_id=config["model_id"])
    detector.predict.return_value = [
        ImagePrediction(1, "a.jpg", 32, 32, detector.model_id, [Detection(1, [2, 3, 10, 10], 0.9)])
    ]
    load = Mock(return_value=detector)
    monkeypatch.setattr(models, "load", load)

    predicted = run_inference_job(config, tmp_path)
    pred_file = predicted / "predictions.jsonl"
    original = pred_file.read_bytes()
    render = Mock()
    monkeypatch.setattr(qualitative, "select_and_render_cases", render)
    review = {**config["eval"], "qualitative_cases_per_type": 1}
    reused = run_evaluation_job({**config, "run_dir": str(predicted), "eval": review}, tmp_path)
    render.assert_called_once()
    labels, predictions, rows, matches = render.call_args.args[:4]
    assert labels["images"][0]["file_name"] == "a.jpg"
    assert predictions[0].image_id == rows[0]["image_id"] == matches[0]["image_id"] == 1
    assert reused == predicted
    assert pred_file.read_bytes() == original
    load.assert_called_once()
    detector.predict.assert_called_once()

    fresh = run_evaluation_job(config, tmp_path)
    render.assert_called_once()
    assert fresh != reused
    assert detector.predict.call_count == 2
    fresh_metrics = json.loads((fresh / "metrics.json").read_text())
    reused_metrics = json.loads((reused / "metrics.json").read_text())
    assert fresh_metrics["fixed"]["tp"] == 1
    for key in ("fixed", "coco"):
        assert fresh_metrics[key] == reused_metrics[key]
