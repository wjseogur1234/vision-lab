"""110 검수 라벨을 원본 수정 없이 한 번만 적용한다."""

from copy import deepcopy

import pytest

from data.review_train import reviewed_annotations

TRAIN = {
    "images": [{"id": 66527, "file_name": "frame.jpg", "width": 640, "height": 360}],
    "annotations": [{"id": uid, "image_id": 66527} for uid in (264954, 264955)],
}
ADD = {
    "annotation_id": "275375", "image_id": "66527", "file_name": "frame.jpg",
    "bbox": "[40.52, 172.66, 65.55, 95.62]",
}
REMOVE = {"image_id": "66527", "annotation_id": "264954"}


def test_review_keeps_source_and_other_annotations():
    source = deepcopy(TRAIN)
    result = reviewed_annotations(source, [ADD], [REMOVE])
    assert source == TRAIN
    assert result[0] == TRAIN["annotations"][1]
    assert [a["id"] for a in result] == [264955, 275375]
    assert result[1]["bbox"] == [40.52, 172.66, 65.55, 95.62]
    assert result[1]["area"] == round(65.55 * 95.62, 2)
    with pytest.raises(ValueError):
        reviewed_annotations(dict(source, annotations=result), [ADD], [REMOVE])


@pytest.mark.parametrize("changes", [
    {"file_name": "wrong.jpg"}, {"annotation_id": "264954"},
    {"bbox": "[639, 1, 2, 10]"}, {"bbox": "[0, 0, 0, 10]"},
])
def test_reject_invalid_addition(changes):
    with pytest.raises(ValueError):
        reviewed_annotations(TRAIN, [ADD | changes], [REMOVE])


def test_removal_requires_matching_image_and_unique_annotation():
    for rows in ([REMOVE, REMOVE], [REMOVE | {"image_id": "1"}]):
        with pytest.raises(ValueError):
            reviewed_annotations(TRAIN, [], rows)
