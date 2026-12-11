"""추론 결과 데이터 스키마 및 JSONL 직렬화 (TASK-03, eval-inference-architecture 5.2절)."""

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = 1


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
        return cls(
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
            image_id=int(data["image_id"]),
            file_name=str(data["file_name"]),
            width=int(data["width"]),
            height=int(data["height"]),
            model_id=str(data["model_id"]),
            detections=[Detection.from_dict(d) for d in data.get("detections", [])],
            batch_size=int(data.get("batch_size", 1)),
            latency_ms=float(data.get("latency_ms", 0.0)),
        )


def clip_xyxy_to_coco_bbox(
    xyxy: Sequence[float], width: float, height: float
) -> list[float] | None:
    """원본 픽셀 [x1, y1, x2, y2]를 이미지 안으로 자른 뒤 COCO [x_min, y_min, w, h]로 바꾼다.

    자른 뒤 w 또는 h가 0 이하이면 None을 반환한다.
    """
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1 = max(0.0, min(float(width), x1))
    x2 = max(0.0, min(float(width), x2))
    y1 = max(0.0, min(float(height), y1))
    y2 = max(0.0, min(float(height), y2))
    w = x2 - x1
    h = y2 - y1
    if w <= 0.0 or h <= 0.0:
        return None
    return [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)]


def write_predictions_jsonl(path: Path, predictions: Iterable[ImagePrediction]) -> int:
    """추론 결과를 JSONL 파일로 저장한다. 저장한 행 수를 반환한다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as stream:
        for pred in predictions:
            stream.write(json.dumps(pred.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_predictions_jsonl(path: Path) -> list[ImagePrediction]:
    """JSONL 파일에서 추론 결과를 읽는다."""
    path = Path(path)
    results: list[ImagePrediction] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            results.append(ImagePrediction.from_dict(json.loads(stripped)))
    return results
