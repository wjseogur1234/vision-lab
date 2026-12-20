"""LibreYOLO 추론용 체크포인트를 만들고 저장 전 원본과 대조한다."""

import math
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from infer import models
from infer.pipeline import load_image_rgb
from infer.schema import ModelSpec
from utils.file_io import sha256_file

# 추론에 쓰는 메타데이터만 통과시킨다. YOLO9의 패딩 위치도 보존한다.
_FIELDS = (
    "schema_version", "libreyolo_version", "model_family", "size", "task", "nc", "names", "imgsz",
)


def inference_checkpoint(checkpoint: dict) -> dict:
    """LibreYOLO가 추론 시 읽는 model을 쓴다. train_model은 학습 재개용이다."""
    missing = {*_FIELDS, "model"} - checkpoint.keys()
    if missing or checkpoint["task"] != "detect":
        raise ValueError(f"LibreYOLO 검출 체크포인트를 확인하세요. 누락 항목 {sorted(missing)}")
    state = checkpoint["model"]
    if not isinstance(state, dict) or not state or not all(
        isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()
    ):
        raise ValueError("추론용 model 파라미터가 올바르지 않습니다.")
    result = {k: checkpoint[k] for k in _FIELDS}
    if "letterbox_pad" in checkpoint:
        result["letterbox_pad"] = checkpoint["letterbox_pad"]
    result["model"] = state
    return result


def _predictions(spec: ModelSpec, images: list, imgsz: int, device: str) -> list:
    detector = models.load(spec, device=device)
    rows = detector.predict(images, conf=0.25, iou=0.6, imgsz=imgsz, max_det=300, batch=1)
    if len(rows) != len(images):
        raise ValueError("검증 이미지 수와 추론 결과 수가 다릅니다.")
    return [row.detections for row in rows]


def verify_predictions(reference: list, exported: list) -> None:
    """같은 입력의 검출 순서, 클래스, 점수와 원본 좌표계의 상자를 확인한다."""
    if not reference or len(reference) != len(exported):
        raise ValueError("추론 결과의 이미지 수가 일치하지 않습니다.")
    for index, (left, right) in enumerate(zip(reference, exported, strict=True)):
        if len(left) != len(right):
            raise ValueError(f"이미지 {index}의 검출 수가 다릅니다.")
        for a, b in zip(left, right, strict=True):
            if (
                a.category_id != b.category_id
                or not math.isclose(a.score, b.score, rel_tol=0, abs_tol=1e-5)
                or not all(
                    math.isclose(x, y, rel_tol=0, abs_tol=1e-4)
                    for x, y in zip(a.bbox, b.bbox, strict=True)
                )
            ):
                raise ValueError(f"이미지 {index}에서 원본과 내보낸 모델의 검출 결과가 다릅니다.")


def write_verified(
    spec: ModelSpec,
    checkpoint: dict,
    target: Path,
    image_paths: list[Path],
    device: str,
) -> dict:
    """검증한 파일만 같은 파일시스템에 공개한다. 동시 실행도 덮어쓰지 않는다."""
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    if not image_paths:
        raise ValueError("비교할 이미지가 필요합니다.")
    payload = inference_checkpoint(checkpoint)
    images = [load_image_rgb(path) for path in image_paths]
    imgsz = int(payload["imgsz"])
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".export-") as folder:
        staged = Path(folder) / target.name
        torch.save(payload, staged)
        saved = torch.load(staged, map_location="cpu", weights_only=True)
        params = saved.pop("model")
        if saved != {k: v for k, v in payload.items() if k != "model"} or (
            params.keys() != payload["model"].keys()
            or any(
                params[k].dtype != v.dtype or not torch.equal(params[k], v)
                for k, v in payload["model"].items()
            )
        ):
            raise ValueError("저장한 모델의 메타데이터나 텐서가 원본과 다릅니다.")
        del params
        digest = sha256_file(staged)
        exported = replace(spec, weights=staged, weights_sha256=digest, train_run_dir=None)
        before = _predictions(spec, images, imgsz, device)
        after = _predictions(exported, images, imgsz, device)
        verify_predictions(before, after)
        if sha256_file(spec.weights) != spec.weights_sha256:
            raise ValueError("내보내는 동안 원본 가중치가 변경됐습니다.")
        result = {
            "sha256": digest,
            "bytes": staged.stat().st_size,
            "verified_images": len(images),
            "detections": sum(map(len, before)),
        }
        os.link(staged, target)
    return result
