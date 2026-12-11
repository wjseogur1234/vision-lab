"""추론 파이프라인: 단건·배치 추론, 직렬화, 지연 시간 측정 (TASK-03)."""

import json
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from infer.models import Detector, sync_if_cuda
from infer.schema import ImagePrediction
from utils.file_io import read_json
from utils.visualizer import PRED_COLOR, draw_boxes, save_image

logger = logging.getLogger(__name__)


def load_image_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def run_single(
    detector: Detector,
    image_path: Path,
    *,
    image_id: int = 1,
    file_name: str | None = None,
    conf: float = 0.25,
    iou: float = 0.6,
    imgsz: int = 640,
    max_det: int = 300,
) -> ImagePrediction:
    """이미지 1장을 추론한다."""
    img = load_image_rgb(Path(image_path))
    preds = detector.predict(
        [img],
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        max_det=max_det,
        batch=1,
        image_ids=[image_id],
        file_names=[file_name or Path(image_path).name],
    )
    return preds[0]


def _predict_chunk(
    detector: Detector,
    chunk: Sequence[dict],
    image_root: Path,
    *,
    conf: float,
    iou: float,
    imgsz: int,
    max_det: int,
) -> tuple[list[Image.Image], list[ImagePrediction]]:
    imgs = [load_image_rgb(image_root / item["file_name"]) for item in chunk]
    ids = [int(item["id"]) for item in chunk]
    names = [str(item["file_name"]) for item in chunk]
    preds = detector.predict(
        imgs,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        max_det=max_det,
        batch=len(chunk),
        image_ids=ids,
        file_names=names,
    )
    return imgs, preds


def run_batch(
    detector: Detector,
    items: Sequence[dict],
    image_root: Path,
    *,
    conf: float = 0.001,
    iou: float = 0.6,
    imgsz: int = 640,
    max_det: int = 300,
    batch_size: int = 16,
) -> list[ImagePrediction]:
    """COCO image dict 목록을 배치 추론한다."""
    if batch_size < 1:
        raise ValueError("batch_size는 1 이상이어야 합니다.")
    image_root = Path(image_root)
    all_preds: list[ImagePrediction] = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        _, batch_preds = _predict_chunk(
            detector,
            chunk,
            image_root,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=max_det,
        )
        all_preds.extend(batch_preds)
    return all_preds


def run_dataset_inference(
    detector: Detector,
    annotation_path: Path,
    image_root: Path,
    output_jsonl: Path,
    *,
    conf: float = 0.001,
    iou: float = 0.6,
    imgsz: int = 640,
    max_det: int = 300,
    batch_size: int = 16,
    limit: int | None = None,
    visualize_dir: Path | None = None,
    visualize_count: int = 0,
    visualize_conf: float = 0.25,
) -> dict:
    """COCO 분할 JSON 전체를 배치 추론해 predictions.jsonl에 스트리밍 저장한다."""
    if batch_size < 1:
        raise ValueError("batch_size는 1 이상이어야 합니다.")
    doc = read_json(annotation_path)
    images = list(doc.get("images", []))
    if limit is not None and limit > 0:
        images = images[: int(limit)]

    image_root = Path(image_root)
    output_jsonl = Path(output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_jsonl.with_suffix(output_jsonl.suffix + ".tmp")

    total_images = 0
    total_detections = 0
    vis_saved = 0
    t_start = time.perf_counter()

    with tmp_path.open("w", encoding="utf-8") as stream:
        for start in tqdm(
            range(0, len(images), batch_size),
            desc=f"추론 {detector.model_id}",
            unit="배치",
        ):
            chunk = images[start : start + batch_size]
            imgs, preds = _predict_chunk(
                detector,
                chunk,
                image_root,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                max_det=max_det,
            )
            for img, pred in zip(imgs, preds):
                stream.write(json.dumps(pred.to_dict(), ensure_ascii=False) + "\n")
                total_images += 1
                total_detections += len(pred.detections)
                if visualize_dir is not None and vis_saved < visualize_count:
                    vis_boxes = [
                        {"bbox": d.bbox, "label": "person", "score": d.score}
                        for d in pred.detections
                        if d.score >= visualize_conf
                    ]
                    rendered = draw_boxes(img, vis_boxes, color=PRED_COLOR, label_key="label")
                    save_image(rendered, Path(visualize_dir) / f"pred_{vis_saved:02d}_id{pred.image_id}.jpg")
                    vis_saved += 1

    os.replace(tmp_path, output_jsonl)
    total_s = time.perf_counter() - t_start
    return {
        "images": total_images,
        "detections": total_detections,
        "total_seconds": round(total_s, 3),
        "images_per_sec": round(total_images / total_s, 2) if total_s > 0 else 0.0,
    }


def _gpu_info_and_busy(device: str) -> tuple[str, bool]:
    if not (device.startswith("cuda") and torch.cuda.is_available()):
        return "cpu", False
    dev_index = 0
    if ":" in device:
        try:
            dev_index = int(device.split(":", 1)[1])
        except ValueError:
            dev_index = 0
    name = torch.cuda.get_device_name(dev_index)
    busy = False
    try:
        import pynvml
    except ImportError:
        return name, False
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(dev_index)
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        my_pid = os.getpid()
        other_procs = [p for p in procs if p.pid != my_pid]
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        busy = bool(other_procs) or int(util.gpu) > 10
        pynvml.nvmlShutdown()
    except (pynvml.NVMLError, OSError, RuntimeError, ValueError):
        busy = False
    return name, busy


def measure_latency(
    detector: Detector,
    annotation_path: Path,
    image_root: Path,
    *,
    warmup: int = 20,
    num_images: int = 200,
    conf: float = 0.001,
    iou: float = 0.6,
    imgsz: int = 640,
    max_det: int = 300,
) -> dict:
    """배치 1 지연 시간을 측정한다(evaluation-protocol 9절).

    파일 읽기를 제외한 모델 호출 1회(전처리·추론·후처리) 시간을 잰다.
    """
    doc = read_json(annotation_path)
    sorted_imgs = sorted(doc.get("images", []), key=lambda item: item["file_name"])
    selected = sorted_imgs[: int(num_images)]
    if not selected:
        raise ValueError(f"지연 측정할 이미지가 없습니다: {annotation_path}")

    image_root = Path(image_root)
    decoded = [load_image_rgb(image_root / item["file_name"]) for item in selected]
    device_name, gpu_busy_before = _gpu_info_and_busy(detector.device)

    # Warmup
    for idx in range(int(warmup)):
        img = decoded[idx % len(decoded)]
        detector.predict(
            [img],
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=max_det,
            batch=1,
            image_ids=[0],
            file_names=["warmup"],
        )

    times_ms: list[float] = []
    for idx, img in enumerate(decoded):
        sync_if_cuda(detector.device)
        t0 = time.perf_counter()
        detector.predict(
            [img],
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=max_det,
            batch=1,
            image_ids=[int(selected[idx]["id"])],
            file_names=[str(selected[idx]["file_name"])],
        )
        sync_if_cuda(detector.device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "device": device_name,
        "batch": 1,
        "warmup": int(warmup),
        "images": len(decoded),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "gpu_busy_before": gpu_busy_before,
    }
