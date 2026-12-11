"""inference 패키지 단위 테스트 (TASK-03, IN-1~IN-9)."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from inference.models import Detector, verify_weights_hash
from inference.schema import (
    Detection,
    ImagePrediction,
    ModelSpec,
    clip_xyxy_to_coco_bbox,
    read_predictions_jsonl,
    write_predictions_jsonl,
)
from inference.visualize import draw_gt_and_predictions, make_side_by_side
from utils.files import sha256_file


def test_clip_xyxy_to_coco_bbox():
    # 이미지 경계 밖 좌표 자르기
    assert clip_xyxy_to_coco_bbox([-10.0, -5.0, 20.5, 30.25], 100, 80) == [0.0, 0.0, 20.5, 30.25]
    assert clip_xyxy_to_coco_bbox([90.0, 70.0, 120.0, 100.0], 100, 80) == [90.0, 70.0, 10.0, 10.0]
    # 면적 0 이하 버리기
    assert clip_xyxy_to_coco_bbox([100.0, 10.0, 120.0, 20.0], 100, 80) is None
    assert clip_xyxy_to_coco_bbox([10.0, 10.0, 10.0, 20.0], 100, 80) is None


def test_predictions_jsonl_roundtrip(tmp_path: Path):
    preds = [
        ImagePrediction(
            image_id=1,
            file_name="a.jpg",
            width=640,
            height=360,
            model_id="m1",
            detections=[
                Detection(category_id=1, bbox=[10.0, 20.0, 30.0, 40.0], score=0.4),
                Detection(category_id=1, bbox=[1.0, 2.0, 3.0, 4.0], score=0.9),
            ],
            batch_size=16,
            latency_ms=2.5,
        ),
        ImagePrediction(
            image_id=2,
            file_name="b.jpg",
            width=640,
            height=360,
            model_id="m1",
            detections=[],
            batch_size=16,
            latency_ms=2.5,
        ),
    ]
    out = tmp_path / "predictions.jsonl"
    assert write_predictions_jsonl(out, preds) == 2
    loaded = read_predictions_jsonl(out)
    assert len(loaded) == 2
    # score 내림차순 정렬 확인
    assert [d.score for d in loaded[0].detections] == [0.9, 0.4]
    assert loaded[1].detections == []


def test_verify_weights_hash(tmp_path: Path):
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"weights-content")
    prefix = sha256_file(weights, 12)
    assert verify_weights_hash(weights, prefix) == prefix
    with pytest.raises(ValueError, match="SHA-256 불일치"):
        verify_weights_hash(weights, "000000000000")


def test_detector_class_map_and_xyxy_conversion():
    captured_kwargs: dict = {}

    class FakeBoxes:
        def __init__(self, xyxy, conf, cls):
            self.xyxy = xyxy
            self.conf = conf
            self.cls = cls

        def __len__(self) -> int:
            return len(self.xyxy)

    class FakeModel:
        def __init__(self):
            self.names = {0: "person", 1: "bicycle", 2: "car"}

        def __call__(self, source, **kwargs):
            captured_kwargs.update(kwargs)
            boxes = FakeBoxes(
                xyxy=torch.tensor(
                    [
                        [10.0, 20.0, 50.0, 100.0],  # person (cls 0)
                        [100.0, 100.0, 150.0, 150.0],  # car (cls 2 -> filtered out)
                        [-5.0, 0.0, 15.0, 25.0],  # person clipped
                    ]
                ),
                conf=torch.tensor([0.75, 0.99, 0.85]),
                cls=torch.tensor([0.0, 2.0, 0.0]),
            )
            return [SimpleNamespace(orig_shape=(360, 640), boxes=boxes)]

    spec = ModelSpec(
        model_id="rfdetr-s.pretrained",
        model="rfdetr-s",
        role="initial_baseline",
        weights=Path("weights/LibreRFDETRs.pt"),
        weights_sha256="e12c99ed5c2c",
        class_map={0: 1},
    )
    detector = Detector(spec, FakeModel(), device="cpu")
    img = Image.fromarray(np.zeros((360, 640, 3), dtype=np.uint8))
    results = detector.predict([img], conf=0.001, iou=0.6, imgsz=640, max_det=300, batch=1)

    assert captured_kwargs["imgsz"] == 640
    assert captured_kwargs["iou"] == 0.6
    assert captured_kwargs["classes"] == [0]
    assert len(results) == 1
    dets = results[0].detections
    assert len(dets) == 2
    assert all(d.category_id == 1 for d in dets)
    # score 내림차순: 0.85(clipped) 먼저, 0.75 나중
    assert dets[0].score == 0.85
    assert dets[0].bbox == [0.0, 0.0, 15.0, 25.0]
    assert dets[1].score == 0.75
    assert dets[1].bbox == [10.0, 20.0, 40.0, 80.0]


def test_visualize_side_by_side():
    img = Image.new("RGB", (100, 80), (50, 50, 50))
    left = draw_gt_and_predictions(
        img, [{"bbox": [10, 10, 20, 20]}], [{"bbox": [12, 12, 20, 20], "label": "TP", "score": 0.9}], title="A"
    )
    right = draw_gt_and_predictions(img, [{"bbox": [10, 10, 20, 20]}], [], title="B")
    comb = make_side_by_side(left, right, gap=4)
    assert comb.size == (204, 80)


def test_load_forces_inner_module_eval_mode(tmp_path: Path, monkeypatch):
    import inference.models as inf_models

    weights = tmp_path / "dfine.pt"
    weights.write_bytes(b"fake-dfine-weights")
    sha = sha256_file(weights, 12)

    class FakeInner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.train()

    class FakeWrapper:
        def __init__(self, path, device="cpu"):
            self.model = FakeInner()
            assert self.model.training is True

    monkeypatch.setattr(inf_models, "LibreYOLO", FakeWrapper)
    spec = ModelSpec(
        model_id="dfine-s.run-005.best",
        model="dfine-s",
        role="finetuned",
        weights=weights,
        weights_sha256=sha,
        class_map={0: 1},
    )
    detector = inf_models.load(spec, device="cpu")
    assert detector._model.model.training is False
