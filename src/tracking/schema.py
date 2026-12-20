"""실험 분류, 실행·모델 이름, 평가 지표와 모델 별칭을 정의한다(ADR-0009)."""

import re

EXPERIMENT_KIND = "custom_model_development"
REGISTERED_MODEL_NAME = "person-detector"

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

ALLOWED_EXPERIMENT_TYPES = ("training", "evaluation")
ALLOWED_OBJECTIVES = (
    "baseline_train",
    "baseline_eval",
    "ablation",
    "tuning",
    "improvement",
    "final_test",
    "repro_check",
    "smoke",
)
ALLOWED_CHANGE_TARGETS = (
    "none",
    "dataset",
    "preprocessing",
    "augmentation",
    "architecture",
    "finetuning",
    "hyperparameter",
    "postprocess",
    "evaluation",
)
ALLOWED_CHANGE_SCOPES = ("single", "multi")
ALLOWED_EXPERIMENT_STATUS = ("running", "valid", "invalid", "failed", "interrupted")
ALLOWED_MODEL_ROLES = ("initial_baseline", "finetuned", "current_best", "candidate")

ROLE_SHORT = {
    "initial_baseline": "init",
    "finetuned": "ft",
    "current_best": "best",
    "candidate": "cand",
}

MAX_RUN_NAME_LEN = 80
_SAFE_TOKEN_RE = re.compile(r"[^a-z0-9_-]+")
_FORBIDDEN_MODEL_NAME_CHARS = re.compile(r"[/:.%\"'\s]+")


def none_if_empty(value: object) -> str:
    """MLflow tag·param 값. `None`이나 빈 문자열은 `none`으로 쓴다."""
    if value is None:
        return "none"
    text = str(value).strip()
    return text if text else "none"


def validate_change_target(change_target: str) -> str:
    if change_target not in ALLOWED_CHANGE_TARGETS:
        raise ValueError(
            f"허용되지 않는 change.target입니다: {change_target!r}. "
            f"허용 값: {', '.join(ALLOWED_CHANGE_TARGETS)}"
        )
    return change_target


def validate_experiment_status(status: str) -> str:
    if status not in ALLOWED_EXPERIMENT_STATUS:
        raise ValueError(f"허용되지 않는 experiment.status입니다: {status!r}")
    return status


def validate_change_scope(scope: str) -> str:
    if scope not in ALLOWED_CHANGE_SCOPES:
        raise ValueError(f"허용되지 않는 change.scope입니다: {scope!r}")
    return scope


def validate_secondary_targets(secondary: str | list[str] | tuple[str, ...] | None) -> str:
    """보조 변경 축을 검증하고 쉼표 구분 문자열 또는 'none'으로 정규화한다."""
    if secondary is None:
        return "none"
    if isinstance(secondary, str):
        stripped = secondary.strip()
        if not stripped or stripped == "none":
            return "none"
        items = [part.strip() for part in stripped.split(",") if part.strip()]
    else:
        items = [str(part).strip() for part in secondary if str(part).strip()]
    if not items:
        return "none"
    for item in items:
        validate_change_target(item)
    return ",".join(items)


def sanitize_token(text: str) -> str:
    cleaned = _SAFE_TOKEN_RE.sub("-", str(text).strip().lower()).strip("-_")
    return cleaned or "unknown"


def shorten_dataset_name(dataset: str) -> str:
    """MLflow Run Name용 짧은 데이터셋 식별자를 만든다."""
    name = str(dataset).strip().lower()
    if name.startswith("detect-person-"):
        name = name.removeprefix("detect-person-")
    elif name.startswith("person-"):
        name = name.removeprefix("person-")
    name = name.replace("all-", "all")
    return sanitize_token(name)


def shorten_model_id(model_id: str) -> str:
    """레지스트리 model_id를 Run Name에 넣기 좋게 축약한다."""
    parts = [p for p in str(model_id).strip().lower().split(".") if p]
    if not parts:
        return "unknown"
    family = sanitize_token(parts[0])
    if len(parts) == 1:
        return family
    second = parts[1]
    if second == "pretrained":
        return f"{family}-pre"
    return f"{family}-{sanitize_token(second).replace('-', '')}"


def _truncate_name(name: str, max_len: int = MAX_RUN_NAME_LEN) -> str:
    if len(name) <= max_len:
        return name
    return name[:max_len].rstrip("-_")


def format_train_run_name(
    seq: str,
    model: str,
    change_target: str,
    change_method: str,
    dataset: str,
) -> str:
    """ADR-0009 3A 학습 MLflow Run Name을 만든다.

    형식: <seq>__<model>__<change.target>-<change.method>__<ds_short>
    """
    validate_change_target(change_target)
    parts = [
        sanitize_token(seq),
        sanitize_token(model),
        f"{sanitize_token(change_target)}-{sanitize_token(change_method)}",
        shorten_dataset_name(dataset),
    ]
    return _truncate_name("__".join(parts))


def _prediction_name(seq: str, model_id: str, dataset: str, split: str, kind: str) -> str:
    """분할과 실행 종류는 긴 모델·데이터셋 이름에도 남긴다."""
    suffix = f"__{sanitize_token(split)}__{kind}"
    if len(suffix) + len(seq) + 6 > MAX_RUN_NAME_LEN:
        raise ValueError("분할 또는 실행 종류가 너무 깁니다.")
    prefix = f"{sanitize_token(seq)}__{shorten_model_id(model_id)}__{shorten_dataset_name(dataset)}"
    return _truncate_name(prefix, MAX_RUN_NAME_LEN - len(suffix)) + suffix


def format_eval_run_name(
    seq: str, split: str, model_id: str, role: str, dataset: str
) -> str:
    """평가 폴더와 MLflow에 같은 이름을 쓴다. 변경 방법은 설정과 태그에 남긴다."""
    role_short = ROLE_SHORT.get(role, sanitize_token(role))
    return _prediction_name(seq, model_id, dataset, split, f"eval-{role_short}")


def format_smoke_run_name(seq: str, model: str) -> str:
    """스모크 실행 폴더 이름을 만든다. 형식: <seq>__<model>__smoke"""
    return _truncate_name(f"{sanitize_token(seq)}__{sanitize_token(model)}__smoke")


def format_infer_run_name(seq: str, split: str, model_id: str, dataset: str) -> str:
    """단독 추론으로 시작한 실행을 표시한다."""
    return _prediction_name(seq, model_id, dataset, split, "infer")


def format_logged_model_name(model_family: str, suffix: str) -> str:
    """MLflow 3.18.0 LoggedModel 이름(금지 문자 `/ : . % " '` 제외)을 만든다."""
    left = _FORBIDDEN_MODEL_NAME_CHARS.sub("-", str(model_family).strip().lower()).strip("-")
    right = _FORBIDDEN_MODEL_NAME_CHARS.sub("-", str(suffix).strip().lower()).strip("-")
    return f"{left or 'model'}__{right or 'run'}"


def registry_alias_for_role(role: str, model_family: str) -> str | None:
    """모델 역할을 MLflow 3 Model Registry 표준 Alias로 변환한다."""
    if role == "current_best":
        return "champion"
    if role == "candidate":
        return "challenger"
    if role == "initial_baseline":
        compact = re.sub(r"[^a-z0-9]+", "", str(model_family).lower())
        return f"baseline-{compact or 'model'}"
    return None
