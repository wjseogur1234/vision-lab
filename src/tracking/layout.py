"""작업별 루트에서 한국 시각으로 실행 폴더를 확보한다."""

import re
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from tracking.schema import OBJECTIVE_NAMES

KST = ZoneInfo("Asia/Seoul")
STAMP = "%Y-%m-%d-%H-%M-%S-%f"


def mlflow_run_name(stamp: str, model_id: str, other: str | None = None) -> str:
    """실행 폴더명 전체와 모델 키를 표시한다. 비교는 A, B 순서를 지킨다."""
    if datetime.strptime(stamp, STAMP).strftime(STAMP) != stamp:
        raise ValueError(f"실행 폴더 시각 형식 오류: {stamp}")
    models = [model_id] if other is None else [model_id, other]
    if any(not model or not model.strip() for model in models):
        raise ValueError("표시할 모델 ID가 필요합니다.")
    return stamp + " " + " vs ".join(model.strip().replace(".", "-") for model in models)


def token(value: object) -> str:
    text = re.sub(r"[-_\s]+", "-", str(value).strip().lower())
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", text):
        raise ValueError(f"실험명 구성 요소를 확인하세요: {value!r}")
    return text


def experiment_name(
    config: dict, kind: str, *, dataset: str, model: str | None = None, role: str | None = None
) -> str:
    """데이터셋과 연구 목적으로 묶는다. 이전 호출의 model과 role은 그룹을 나누지 않는다."""
    tracking = config.get("tracking") or {}
    for explicit in (config.get("experiment_name"), tracking.get("experiment")):
        if explicit is not None and str(explicit).strip():
            return str(explicit).strip()

    objective = tracking.get("experiment_objective") or config.get("experiment_objective")
    if kind == "train":
        purpose = config.get("purpose")
        if purpose == "initial_baseline":
            objective = "p2-init"
        elif not objective:
            objective = "baseline_train" if not purpose or purpose == "manual" else purpose
    elif kind == "eval":
        objective = objective or "baseline_eval"
    else:
        objective = kind
    purpose_name = OBJECTIVE_NAMES.get(objective, objective)
    result = f"{token(dataset)}_{token(purpose_name)}"
    if len(result) > 200:
        raise ValueError(f"실험명이 너무 깁니다: {result}")
    return result


def model_variant(config: dict, model: str) -> str:
    """기존 실험명의 모델 변형을 개별 실행에서 찾을 수 있게 보존한다."""
    variant = (config.get("naming") or {}).get("variant")
    if variant:
        return token(variant)
    if config.get("purpose") == "initial_baseline":
        return "p2-init"
    tracking = config.get("tracking") or {}
    target = tracking.get("change_target")
    method = tracking.get("change_method")
    if model == "yolo9_p2-s" and method in (None, "vanilla_finetune", "p2_head"):
        return "with-p2-head"
    if target == "architecture" and method:
        return token(f"with-{method}")
    if target == "augmentation" and method:
        return token(f"aug-{method}")
    if method and method not in {"none", "vanilla_finetune", "pretrained"}:
        return token(method)
    return "baseline"


def model_tags(config: dict, model: str) -> dict[str, str]:
    """표시용 모델 구성은 그룹 이름과 분리한다."""
    tags = {"model.variant": model_variant(config, model)}
    naming = config.get("naming") or {}
    for key in ("backbone", "neck"):
        if naming.get(key):
            tags[f"model.{key}"] = token(naming[key])
    return tags


def format_run_name(started: datetime) -> str:
    if started.utcoffset() is None:
        raise ValueError("시간대가 있는 시각이 필요합니다.")
    return started.astimezone(KST).strftime(STAMP)


def allocate(
    root: Path, experiment: str, kind: str, *, seed: int | None = None
) -> tuple[Path, dict]:
    """실험명은 경로에 쓰지 않는다. 충돌 시 다음 마이크로초를 원자적으로 확보한다."""
    if not experiment.strip() or kind not in {"train", "eval", "infer", "smoke", "compare"}:
        raise ValueError("실험명과 실행 종류를 확인하세요.")
    root.mkdir(parents=True, exist_ok=True)
    started = datetime.now(KST).astimezone(KST)
    while True:
        folder = root / format_run_name(started)
        try:
            folder.mkdir()
        except FileExistsError:
            started += timedelta(microseconds=1)
        else:
            break
    (folder / ".hydra").mkdir()
    return folder, {
        "schema_version": 2,
        "run_id": str(uuid.uuid4()),
        "experiment_name": experiment,
        "run_name": folder.name,
        "kind": kind,
        "seed": seed,
        "timezone": "Asia/Seoul",
        "time_precision": "microseconds",
        "created_at": started.isoformat(timespec="microseconds"),
        "finished_at": None,
        "status": "running",
    }


def training_paths(run: Path) -> None:
    """LibreYOLO가 학습과 재개에 사용하는 실제 폴더를 만든다."""
    (run / "weights").mkdir()


def configuration(run: Path) -> Path:
    return run / ".hydra" if (run / ".hydra").is_dir() else run


def evaluation(run: Path) -> Path:
    return run / "evaluation" if (run / "metadata").is_dir() else run


def artifacts(run: Path) -> Path:
    """구형 evaluation/ 폴더를 넘겨도 실행 루트에서 파생 파일을 관리한다."""
    if run.name == "evaluation" and (run.parent / "metadata").is_dir():
        run = run.parent
    return run / "artifacts"


def metadata(run: Path) -> Path:
    return run / "metadata" if (run / "metadata").is_dir() else run
