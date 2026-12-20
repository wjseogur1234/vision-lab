"""추론 결과 데이터 스키마 및 JSONL 직렬화 (TASK-03, eval-inference-architecture 5.2절)."""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from utils.file_io import read_jsonl, write_jsonl

SCHEMA_VERSION = 1


def prediction_options(inference: dict) -> dict:
    """추론, 지연 측정, 평가 조건에 같은 값을 적용한다."""
    return {
        "imgsz": int(inference["imgsz"]),
        "conf": float(inference["conf"]),
        "iou": float(inference["iou"]),
        "max_det": int(inference["max_det"]),
    }


@dataclass(frozen=True)
class ModelSpec:
    """모델 레지스트리 항목(configs/eval/models.yaml)."""

    model_id: str
    model: str
    role: str
    weights: Path
    weights_sha256: str
    class_map: dict[int, int]
    train_run_dir: Path | None = None
    initial_baseline: str | None = None
    logged_model_id: str | None = None
    registry_version: str | None = None


@dataclass(frozen=True)
class Detection:
    category_id: int
    bbox: list[float]  # COCO [x_min, y_min, w, h] px
    score: float

    def to_dict(self) -> dict:
        return {
            "category_id": int(self.category_id),
            "bbox": [round(float(v), 2) for v in self.bbox],
            "score": round(float(self.score), 4),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Detection":
        bbox = [float(v) for v in data["bbox"]]
        if len(bbox) != 4:
            raise ValueError(f"bbox는 4개 값이어야 합니다: {bbox!r}")
        return cls(
            category_id=int(data["category_id"]),
            bbox=bbox,
            score=float(data["score"]),
        )


@dataclass(frozen=True)
class ImagePrediction:
    image_id: int
    file_name: str
    width: int
    height: int
    model_id: str
    detections: list[Detection]
    batch_size: int = 1
    latency_ms: float = 0.0
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict:
        ordered = sorted(self.detections, key=lambda det: det.score, reverse=True)
        return {
            "schema_version": int(self.schema_version),
            "image_id": int(self.image_id),
            "file_name": str(self.file_name),
            "width": int(self.width),
            "height": int(self.height),
            "model_id": str(self.model_id),
            "detections": [det.to_dict() for det in ordered],
            "batch_size": int(self.batch_size),
            "latency_ms": round(float(self.latency_ms), 3),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ImagePrediction":
        if not isinstance(data.get("detections"), list):
            raise TypeError("예측 행의 detections는 목록이어야 합니다. 검출이 없으면 []를 씁니다.")
        return cls(
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
            image_id=int(data["image_id"]),
            file_name=str(data["file_name"]),
            width=int(data["width"]),
            height=int(data["height"]),
            model_id=str(data["model_id"]),
            detections=[Detection.from_dict(d) for d in data["detections"]],
            batch_size=int(data.get("batch_size", 1)),
            latency_ms=float(data.get("latency_ms", 0.0)),
        )


def write_predictions_json(path: Path, predictions: Iterable[ImagePrediction]) -> int:
    """대용량 배열을 한 이미지씩 쓴다. 검수 앱도 같은 순서로 읽는다."""
    count = 0
    with path.open("w", encoding="utf-8") as stream:
        stream.write("[\n")
        for item in predictions:
            if count:
                stream.write(",\n")
            stream.write(json.dumps(item.to_dict(), ensure_ascii=False))
            count += 1
        stream.write("\n]\n")
    return count


def write_predictions_jsonl(path: Path, predictions: Iterable[ImagePrediction]) -> int:
    """추론 결과를 JSONL 파일로 저장한다. 저장한 행 수를 반환한다."""
    return write_jsonl(path, (pred.to_dict() for pred in predictions))


def read_predictions_jsonl(path: Path) -> list[ImagePrediction]:
    """JSONL 파일에서 추론 결과를 읽는다."""
    return [ImagePrediction.from_dict(item) for item in read_jsonl(path)]
