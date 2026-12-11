"""LibreYOLO 모델 로딩 및 추론 어댑터 (TASK-03, IN-1~IN-9).

프로젝트에서 libreyolo 추론 API를 import하는 유일한 모듈이다.
"""

import hashlib
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from libreyolo import LibreYOLO
from PIL import Image

from inference.schema import Detection, ImagePrediction, ModelSpec, clip_xyxy_to_coco_bbox


def sha256_prefix(path: Path, length: int = 12) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def verify_weights_hash(weights: Path, expected_prefix: str) -> str:
    """가중치 파일의 SHA-256 앞자리가 레지스트리와 일치하는지 검사한다(IN-8)."""
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(f"가중치 파일이 없습니다: {weights}")
    actual = sha256_prefix(weights, length=len(expected_prefix))
    if actual.lower() != expected_prefix.lower():
        raise ValueError(
            f"가중치 SHA-256 불일치({weights}): expected={expected_prefix}, actual={actual}"
        )
    return actual


def _sync_if_cuda(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _extract_detections(
    result,
    width: int,
    height: int,
    class_map: dict[int, int],
) -> list[Detection]:
    """LibreYOLO Results에서 boxes.xyxy를 COCO [x_min, y_min, w, h]로 변환한다.

    주의: boxes.xywh는 중심 좌표(cx, cy, w, h)이므로 쓰지 않는다.
    """
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    xyxy_arr = boxes.xyxy.detach().cpu().numpy()
    conf_arr = boxes.conf.detach().cpu().numpy()
    cls_arr = boxes.cls.detach().cpu().numpy()

    detections: list[Detection] = []
    for xyxy, score, cls_idx in zip(xyxy_arr, conf_arr, cls_arr):
        cls_int = int(cls_idx)
        if cls_int not in class_map:
            continue
        bbox = clip_xyxy_to_coco_bbox(xyxy, width, height)
        if bbox is None:
            continue
        detections.append(
            Detection(
                category_id=int(class_map[cls_int]),
                bbox=bbox,
                score=round(float(score), 4),
            )
        )
    detections.sort(key=lambda det: det.score, reverse=True)
    return detections


class Detector:
    """모델·체크포인트에 독립적인 보행자 검출기 래퍼."""

    def __init__(self, spec: ModelSpec, model, *, device: str = "cuda"):
        self.spec = spec
        self.device = device
        self._model = model
        self._allowed_classes = sorted(spec.class_map.keys())

    @property
    def model_id(self) -> str:
        return self.spec.model_id

    @property
    def names(self) -> dict:
        return getattr(self._model, "names", {})

    def predict(
        self,
        images: Image.Image | np.ndarray | Path | str | Sequence[Image.Image | np.ndarray | Path | str],
        *,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        max_det: int = 300,
        batch: int | None = None,
        image_ids: Sequence[int] | None = None,
        file_names: Sequence[str] | None = None,
    ) -> list[ImagePrediction]:
        """단건 또는 배치 이미지를 추론해 ImagePrediction 목록을 반환한다.

        imgsz는 항상 명시적으로 전달한다(rfdetr-s 기본값 512 방지).
        """
        if isinstance(images, (Image.Image, np.ndarray, Path, str)):
            inputs = [images]
        else:
            inputs = list(images)
        if not inputs:
            return []

        eff_batch = int(batch) if batch is not None else len(inputs)
        source = [str(item) if isinstance(item, Path) else item for item in inputs]

        _sync_if_cuda(self.device)
        t0 = time.perf_counter()
        raw_results = self._model(
            source,
            conf=float(conf),
            iou=float(iou),
            imgsz=int(imgsz),
            classes=self._allowed_classes,
            max_det=int(max_det),
            batch=eff_batch,
        )
        _sync_if_cuda(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_image_ms = elapsed_ms / len(inputs)

        results_list = raw_results if isinstance(raw_results, list) else [raw_results]
        if len(results_list) != len(inputs):
            raise RuntimeError(
                f"추론 결과 수({len(results_list)})가 입력 이미지 수({len(inputs)})와 다릅니다."
            )

        predictions: list[ImagePrediction] = []
        for idx, res in enumerate(results_list):
            orig_h, orig_w = (int(v) for v in res.orig_shape[:2])
            img_id = int(image_ids[idx]) if image_ids is not None else idx + 1
            fname = str(file_names[idx]) if file_names is not None else f"image_{idx}"
            dets = _extract_detections(res, orig_w, orig_h, self.spec.class_map)
            predictions.append(
                ImagePrediction(
                    image_id=img_id,
                    file_name=fname,
                    width=orig_w,
                    height=orig_h,
                    model_id=self.spec.model_id,
                    detections=dets,
                    batch_size=eff_batch,
                    latency_ms=round(per_image_ms, 3),
                )
            )
        return predictions


def load(
    spec: ModelSpec,
    device: str = "cuda",
    *,
    verify_hash: bool = True,
) -> Detector:
    """레지스트리 항목으로 가중치를 검증하고 Detector를 적재한다."""
    if verify_hash and spec.weights_sha256:
        verify_weights_hash(spec.weights, spec.weights_sha256)
    elif not Path(spec.weights).is_file():
        raise FileNotFoundError(f"가중치 파일이 없습니다: {spec.weights}")

    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    try:
        model = LibreYOLO(str(spec.weights), device=device)
    except TypeError:
        model = LibreYOLO(str(spec.weights))
        if hasattr(model, "to"):
            model.to(device)
    # LibreYOLO 1.8.0의 LibreDFINE은 nc != 80 체크포인트 로드 시 모델을 재구성하며
    # eval()을 호출하지 않아 training=True로 남는다. 모든 모델에 eval()을 강제한다.
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "eval"):
        inner.eval()
    return Detector(spec, model, device=device)
