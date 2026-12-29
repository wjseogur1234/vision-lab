"""lab과 FiftyOne이 공유하는 실행 표시 규칙. 표준 라이브러리만 사용한다."""

from datetime import datetime

STAMP = "%Y-%m-%d-%H-%M-%S-%f"
REVIEW_ROLES = ("finetuned", "initial_baseline", "candidate", "current_best")
REVIEW_THRESHOLDS = (0.25, 0.5)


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


def review_prefix(kind: str, stamp: str) -> str:
    """평가 전체 뷰 이름 또는 비교 뷰의 공통 검색어를 반환한다."""
    if kind not in {"eval", "compare"} or not valid_stamp(stamp):
        raise ValueError(f"Invalid review kind or timestamp: {kind} / {stamp}")
    return f"{kind}-{stamp}"


def run_route(experiment_id: str, run_id: str) -> str:
    return f"#/experiments/{experiment_id}/runs/{run_id}"


def browser_url(uri: str, route: str) -> str:
    """Compose 내부 주소를 호스트에서 열 수 있는 주소로 바꾼다."""
    if uri.rstrip("/") == "http://mlflow:5000":
        uri = "http://127.0.0.1:5000"
    return f"{uri.rstrip('/')}/{route}"
