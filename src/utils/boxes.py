"""상자 좌표 변환과 IoU. 좌표 단위는 픽셀이다.

- `xyxy`: `[x1, y1, x2, y2]`
- COCO `bbox`: `[x_min, y_min, w, h]`. 중심 좌표 형식이 아니다.
"""

from collections.abc import Sequence

import numpy as np


def clip_xyxy_to_coco_bbox(
    xyxy: Sequence[float], width: float, height: float
) -> list[float] | None:
    """`xyxy`를 이미지 안으로 자른 뒤 COCO `bbox`로 바꾼다. 소수 둘째 자리로 반올림한다.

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


def compute_iou_matrix(pred_boxes: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    """COCO `bbox` 배열 간 IoU 행렬(N x M)을 계산한다."""
    if pred_boxes.size == 0 or gt_boxes.size == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float64)

    px1 = pred_boxes[:, 0:1]
    py1 = pred_boxes[:, 1:2]
    px2 = px1 + np.maximum(0.0, pred_boxes[:, 2:3])
    py2 = py1 + np.maximum(0.0, pred_boxes[:, 3:4])

    gx1 = gt_boxes[:, 0:1].T
    gy1 = gt_boxes[:, 1:2].T
    gx2 = gx1 + np.maximum(0.0, gt_boxes[:, 2:3].T)
    gy2 = gy1 + np.maximum(0.0, gt_boxes[:, 3:4].T)

    inter_w = np.maximum(0.0, np.minimum(px2, gx2) - np.maximum(px1, gx1))
    inter_h = np.maximum(0.0, np.minimum(py2, gy2) - np.maximum(py1, gy1))
    inter = inter_w * inter_h

    area_p = np.maximum(0.0, pred_boxes[:, 2:3]) * np.maximum(0.0, pred_boxes[:, 3:4])
    area_g = np.maximum(0.0, gt_boxes[:, 2:3].T) * np.maximum(0.0, gt_boxes[:, 3:4].T)
    union = area_p + area_g - inter
    return np.divide(inter, union, out=np.zeros_like(union), where=union > 0.0)
