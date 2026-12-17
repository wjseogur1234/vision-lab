"""FiftyOne용 평가 결과 연결 검증."""

import pytest

from eval.review_results import review_boxes


def test_review_boxes_use_raw_index_and_missed_annotation():
    image = {"id": 1, "file_name": "a.jpg", "width": 640, "height": 360}
    pred = {
        "image_id": 1, "file_name": "a.jpg", "width": 640, "height": 360,
        "detections": [
            {"score": 0.1, "bbox": [0, 0, 1, 1]},
            {"score": 0.4, "bbox": [1, 2, 3, 4]},
            {"score": 0.9, "bbox": [5, 6, 7, 8]},
        ],
    }
    match = {
        "image_id": 1, "file_name": "a.jpg",
        "predictions": [
            {"result": "tp", "score": 0.9, "index": 2, "iou": 0.9, "ann_id": 9},
            {"result": "fp", "score": 0.4, "index": 1, "iou": 0.0, "ann_id": None},
        ],
        "missed": [{"ann_id": 10, "best_iou": 0.2}],
    }
    gt = {9: [5, 6, 7, 9], 10: [22, 33, 44, 55]}
    boxes = review_boxes(pred, match, image, gt)
    assert boxes["tp"][0][0] == pred["detections"][2]["bbox"]
    assert boxes["fp"][0][0] == pred["detections"][1]["bbox"]
    assert boxes["fn"] == [(gt[10], {"coco_id": 10, "best_iou": 0.2})]
    with pytest.raises(ValueError, match="Image mismatch"):
        review_boxes(pred, match, dict(image, file_name="b.jpg"), gt)
    with pytest.raises(ValueError, match="Missing ground truth"):
        review_boxes(pred, dict(match, missed=[]), image, gt)
