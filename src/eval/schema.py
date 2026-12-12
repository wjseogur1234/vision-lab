"""평가 지표의 이름과 출력 순서. 비교 결과와 MLflow에서도 같은 이름을 쓴다."""

# COCOeval.stats의 순서를 유지한다. 마지막 AR_large는 현재 출력 규격에서 제외한다.
# 값은 지표가 적용되는 크기 구간이다. None은 모든 크기를 뜻한다.
COCO_SIZE_BY_KEY = {
    "AP50-95": None,
    "AP50": None,
    "AP75": None,
    "AP_small": "small",
    "AP_medium": "medium",
    "AP_large": "large",
    "AR1": None,
    "AR10": None,
    "AR100": None,
    "AR_small": "small",
    "AR_medium": "medium",
}
COCO_KEYS = tuple(COCO_SIZE_BY_KEY)
DETECTION_KEYS = ("tp", "fp", "fn", "precision", "recall", "f1")
FIXED_KEYS = (*DETECTION_KEYS, "recall_small", "recall_medium")
BEST_CONF_KEYS = ("conf", *DETECTION_KEYS)
NEGATIVE_KEYS = ("images", "fp_images", "fp")
LATENCY_KEYS = ("mean_ms", "p50_ms", "p95_ms")
