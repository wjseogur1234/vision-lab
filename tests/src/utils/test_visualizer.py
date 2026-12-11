from PIL import Image

from utils.visualizer import draw_gt_and_predictions, make_side_by_side


def test_visualize_side_by_side():
    img = Image.new("RGB", (100, 80), (50, 50, 50))
    left = draw_gt_and_predictions(
        img, [{"bbox": [10, 10, 20, 20]}], [{"bbox": [12, 12, 20, 20], "label": "TP", "score": 0.9}], title="A"
    )
    right = draw_gt_and_predictions(img, [{"bbox": [10, 10, 20, 20]}], [], title="B")
    comb = make_side_by_side(left, right, gap=4)
    assert comb.size == (204, 80)
