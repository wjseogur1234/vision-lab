import numpy as np
import pytest

from utils.boxes import clip_xyxy_to_coco_bbox, compute_iou_matrix


def test_clip_xyxy_to_coco_bbox():
    # 이미지 경계 밖 좌표 자르기
    assert clip_xyxy_to_coco_bbox([-10.0, -5.0, 20.5, 30.25], 100, 80) == [0.0, 0.0, 20.5, 30.25]
    assert clip_xyxy_to_coco_bbox([90.0, 70.0, 120.0, 100.0], 100, 80) == [90.0, 70.0, 10.0, 10.0]
    # 면적 0 이하 버리기
    assert clip_xyxy_to_coco_bbox([100.0, 10.0, 120.0, 20.0], 100, 80) is None
    assert clip_xyxy_to_coco_bbox([10.0, 10.0, 10.0, 20.0], 100, 80) is None


def test_compute_iou_matrix_uses_coco_xywh():
    pred = np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 5.0, 5.0]])
    gt = np.array([[5.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]])

    iou = compute_iou_matrix(pred, gt)

    assert iou.shape == (2, 2)
    # 겹침 50, 합집합 150
    assert iou[0, 0] == pytest.approx(50.0 / 150.0)
    assert iou[0, 1] == pytest.approx(1.0)
    assert iou[1].tolist() == [0.0, 0.0]


def test_compute_iou_matrix_empty_input_keeps_shape():
    assert compute_iou_matrix(np.zeros((0, 4)), np.ones((3, 4))).shape == (0, 3)
    assert compute_iou_matrix(np.ones((2, 4)), np.zeros((0, 4))).shape == (2, 0)


def test_zero_area_boxes_have_zero_iou():
    boxes = np.array([[0, 0, 0, 2], [0, 0, 1, 1]])
    with np.errstate(divide="raise", invalid="raise"):
        np.testing.assert_array_equal(compute_iou_matrix(boxes, boxes), [[0, 0], [0, 1]])
