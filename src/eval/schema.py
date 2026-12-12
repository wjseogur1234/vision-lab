"""평가 결과 CSV의 열과 출력 순서를 정의한다."""

from tracking.schema import BEST_CONF_KEYS, DETECTION_KEYS

PER_IMAGE_FIELDS = ("image_id", "file_name", "gt", "pred", "tp", "fp", "fn", "is_negative")
CONFUSION_FIELDS = ("gt_class", "pred_person", "pred_background")
PR_FIELDS = ("recall", "precision", "score")
CONF_SWEEP_FIELDS = BEST_CONF_KEYS
IOU_SWEEP_FIELDS = ("iou", *DETECTION_KEYS)

SLICE_FIELDS = (
    "slice_key",
    "slice_value",
    "images",
    "gt",
    *DETECTION_KEYS,
    "AP50",
    "AP50-95",
    "low_sample",
    "missing_share",
)

SLICE_IDENTIFIERS = ("slice_key", "slice_value", "images", "gt", "low_sample")
SLICE_RATES = ("recall", "precision", "f1", "AP50", "AP50-95")
SLICE_COUNTS = ("fn", "fp")
