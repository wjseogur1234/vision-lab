"""작업별 루트에서 한국 시각으로 실행 폴더를 확보한다."""

import re
import uuid
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

KST = ZoneInfo("Asia/Seoul")
STAMP = "%Y-%m-%d-%H-%M-%S-%f"


def token(value: object) -> str:
    text = re.sub(r"[-_\s]+", "-", str(value).strip().lower())
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", text):
        raise ValueError(f"실험명 구성 요소를 확인하세요: {value!r}")
    return text


def _settings(options: dict) -> list[str]:
    parts = []
    if options.get("batch") is not None:
        parts.append(f"bs{int(options['batch'])}")
    if options.get("lr0") is not None:
        lr = Decimal(str(options["lr0"]))
        if not lr.is_finite() or lr <= 0:
            raise ValueError("학습률은 양수여야 합니다.")
        parts.append("lr" + format(lr.normalize(), "e").replace("e+", "e"))
    size = options.get("imgsz", 640)
    if size != 640:
        width, height = size if isinstance(size, (list, tuple)) else (size, size)
        parts.append(f"img{int(width)}x{int(height)}")
    for key, unit in (("epochs", "ep"), ("iterations", "iter"), ("steps", "step")):
        if options.get(key) is not None:
            parts.append(f"{int(options[key])}{unit}")
    return parts


def experiment_name(
    config: dict, kind: str, *, model: str, dataset: str, role: str | None = None
) -> str:
    """CLI 덮어쓰기를 적용한 설정으로 실험명을 만든다. 모델 ID는 그대로 둔다."""
    explicit = config.get("experiment_name") or (config.get("tracking") or {}).get("experiment")
    if explicit and str(explicit).strip():
        return str(explicit).strip()
    naming = config.get("naming") or {}
    variant = naming.get("variant")
    components = [model]
    for key in ("backbone", "neck"):
        if naming.get(key):
            components.append(naming[key])
    components.append(dataset)
    if kind in {"train", "smoke"}:
        options = config["train"]
        if kind == "smoke":
            variant = "smoke"
        elif not variant:
            tracking = config.get("tracking", {})
            target = tracking.get("change_target")
            method = tracking.get("change_method")
            if config.get("purpose") == "initial_baseline":
                variant = "p2-init"
            elif model == "yolo9_p2-s" and method in (None, "vanilla_finetune"):
                variant = "with-p2-head"
            elif target == "architecture" and method:
                variant = f"with-{method}"
            elif target == "augmentation" and method:
                variant = f"aug-{method}"
            elif method and method not in {"vanilla_finetune", "pretrained"}:
                variant = method
            else:
                variant = "baseline"
        components.append(variant)
    else:
        options = config["inference"]
        weight = "pretrained" if role == "initial_baseline" else role or "model"
        objective = config.get("experiment_objective") or kind
        if objective == "baseline_eval":
            objective = "eval"
        components.append(f"{variant or objective}-{weight}-{config['split']}")
    result = "_".join([*(token(c) for c in components), *_settings(options)])
    if len(result) > 200 or not re.fullmatch(r"[a-z0-9_-]+", result):
        raise ValueError(f"실험명을 확인하세요: {result}")
    return result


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
    """LibreYOLO가 요구하는 경로로 체크포인트를 공유한다."""
    (run / "checkpoints").mkdir()
    (run / "weights").symlink_to("checkpoints", target_is_directory=True)


def configuration(run: Path) -> Path:
    return run / ".hydra" if (run / ".hydra").is_dir() else run


def evaluation(run: Path) -> Path:
    return run / "evaluation" if (run / "metadata").is_dir() else run


def metadata(run: Path) -> Path:
    return run / "metadata" if (run / "metadata").is_dir() else run
