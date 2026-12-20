"""inference 패키지 단위 테스트 (TASK-03, IN-1~IN-9)."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from infer.models import Detector, verify_weights_hash
from infer.pipeline import measure_latency, run_batch, run_dataset_inference
from infer.schema import (
    Detection,
    ImagePrediction,
    ModelSpec,
    prediction_options,
    read_predictions_jsonl,
    write_predictions_jsonl,
)
from utils.file_io import sha256_file, write_json


def test_latency_hash_uses_only_measured_images_in_file_order(tmp_path):
    annotation = tmp_path / "val.json"
    detector = SimpleNamespace(device="cpu", predict=lambda *args, **kwargs: [])
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        Image.new("RGB", (4, 4)).save(tmp_path / name)

    def measure(names):
        images = [{"id": ord(name), "file_name": f"{name}.jpg"} for name in names]
        write_json(annotation, {"images": images})
        return measure_latency(detector, annotation, tmp_path, warmup=0, num_images=2)

    result = measure("cba")
    assert result["annotation_split"] == "val"
    assert result["images"] == 2
    assert result["sample_sha256"] == measure("ab")["sample_sha256"]
    assert result["sample_sha256"] != measure("ac")["sample_sha256"]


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


def test_batch_and_jsonl_keep_order_and_partial_batch(tmp_path: Path):
    items = [{"id": i, "file_name": f"{i}.jpg"} for i in (3, 1, 2)]
    for item in items:
        Image.new("RGB", (8, 8)).save(tmp_path / item["file_name"])
    labels = tmp_path / "val.json"
    write_json(labels, {"images": items})

    def predict(images, *, image_ids, file_names, batch, **kwargs):
        assert batch == len(images)
        return [
            ImagePrediction(i, name, 8, 8, "model", [], batch_size=batch)
            for i, name in zip(image_ids, file_names)
        ]

    detector = SimpleNamespace(model_id="model", predict=predict)
    batch = run_batch(detector, items, tmp_path, batch_size=2)
    output = tmp_path / "run" / "predictions.jsonl"
    summary = run_dataset_inference(detector, labels, tmp_path, output, batch_size=2)

    assert read_predictions_jsonl(output) == batch
    assert [(p.image_id, p.batch_size) for p in batch] == [(3, 2), (1, 2), (2, 1)]
    assert summary["images"] == 3
    assert summary["detections"] == 0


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


def test_load_forces_inner_module_eval_mode(tmp_path: Path, monkeypatch):
    import infer.models as inf_models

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
        model_id="dfine-s.7670b377.best",
        model="dfine-s",
        role="finetuned",
        weights=weights,
        weights_sha256=sha,
        class_map={0: 1},
    )
    detector = inf_models.load(spec, device="cpu")
    assert detector._model.model.training is False


@pytest.mark.parametrize("batch_size", [0, -1])
def test_invalid_batch_size_preserves_predictions(tmp_path, batch_size):
    detector = SimpleNamespace(model_id="test")
    output = tmp_path / "predictions.jsonl"
    output.write_text("previous result")
    annotation = tmp_path / "val.json"
    annotation.write_text('{"images": []}')
    with pytest.raises(ValueError, match="batch_size"):
        run_dataset_inference(detector, annotation, tmp_path, output, batch_size=batch_size)
    with pytest.raises(ValueError, match="batch_size"):
        run_batch(detector, [], tmp_path, batch_size=batch_size)
    assert output.read_text() == "previous result"
    assert not (tmp_path / "predictions.jsonl.tmp").exists()


@pytest.mark.parametrize("row", [{}, {"detections": None}, {"detections": {}}])
def test_jsonl_requires_an_explicit_detection_list(row):
    with pytest.raises(TypeError, match="detections"):
        ImagePrediction.from_dict(row)


def test_prediction_options_keep_four_conditions_as_numbers():
    options = prediction_options(
        {"imgsz": "640", "conf": "0.001", "iou": 0.6, "max_det": 300.0, "batch": 16}
    )

    assert options == {"imgsz": 640, "conf": 0.001, "iou": 0.6, "max_det": 300}
    assert all(isinstance(options[key], int) for key in ("imgsz", "max_det"))
    assert all(isinstance(options[key], float) for key in ("conf", "iou"))
