"""lab과 FiftyOne이 공유하는 실행 표시 규칙. 표준 라이브러리만 사용한다."""

import os
import re
from datetime import datetime
from urllib.parse import urlsplit

STAMP = "%Y-%m-%d-%H-%M-%S-%f"
REVIEW_ROLES = ("finetuned", "initial_baseline", "candidate", "current_best")
REVIEW_THRESHOLDS = (0.25, 0.5)
REVIEW_SPLITS = ("val", "test")
CASE_LABELS = {
    "fn_heavy": "미검출 다수", "fp_heavy": "오검출 다수", "negative_fp": "배경 오검출",
    "low_iou_tp": "낮은 IoU", "low_conf_tp": "낮은 신뢰도", "tp_sample": "정검출 표본",
}


def valid_stamp(stamp: str) -> bool:
    """실재하는 시각과 여섯 자리 마이크로초를 모두 확인한다."""
    try:
        return datetime.strptime(stamp, STAMP).strftime(STAMP) == stamp
    except (ValueError, TypeError):
        return False


def mlflow_run_name(stamp: str, model_id: str, other: str | None = None) -> str:
    """실행 폴더명 전체와 모델 키를 표시한다. 비교는 A, B 순서를 지킨다."""
    if not valid_stamp(stamp):
        raise ValueError(f"실행 폴더 시각 형식 오류: {stamp}")
    models = [model_id] if other is None else [model_id, other]
    if any(not model or not model.strip() for model in models):
        raise ValueError("표시할 모델 ID가 필요합니다.")
    return stamp + " " + " vs ".join(model.strip().replace(".", "-") for model in models)


def _checkpoint(model_id: str) -> tuple[str, str]:
    """학습 UUID는 표시에서만 생략한다. 사용자 지정 모델 키는 보존한다."""
    family, _, key = model_id.partition(".")
    return family, re.sub(r"^[0-9a-fA-F]{8}\.", "", key)


def review_prefix(model_id: str, other: str | None = None) -> str:
    """검수 화면과 실행 색인에서 같은 모델·체크포인트로 검색한다."""
    family, key = _checkpoint(model_id)
    if not other:
        return f"{family} · {key}" if key else family
    second, other_key = _checkpoint(other)
    if family == second and key and other_key:
        if key == other_key:
            return f"{model_id} vs {other}"
        return f"{family} · {key} vs {other_key}"
    return f"{family} {key}".strip() + " vs " + f"{second} {other_key}".strip()


def run_route(experiment_id: str, run_id: str) -> str:
    return f"#/experiments/{experiment_id}/runs/{run_id}"


def public_url(name: str, port: int) -> str:
    """검수 화면과 실행 색인에서 함께 쓰는 브라우저 주소를 확인한다."""
    base = os.environ.get(name, f"http://127.0.0.1:{port}").rstrip("/")
    url = urlsplit(base)
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.query or url.fragment or any(c.isspace() or c in "()<>\\[]" for c in base)):
        raise ValueError(f"잘못된 공개 주소: {name}")
    return base


def browser_url(uri: str, route: str) -> str:
    """Compose 내부 주소를 호스트에서 열 수 있는 주소로 바꾼다."""
    if uri.rstrip("/") == "http://mlflow:5000":
        uri = public_url("MLFLOW_PUBLIC_URL", 5000)
    return f"{uri.rstrip('/')}/{route}"
