"""실험을 조건별로 묶고 개별 실행의 경로를 배정한다."""

import json
import re
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

KST = timezone(timedelta(hours=9), "KST")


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


def format_run_name(started: datetime, seed: int | None = None) -> str:
    if started.utcoffset() is None:
        raise ValueError("시간대가 있는 시각이 필요합니다.")
    stamp = started.astimezone(KST).strftime("%Y-%m-%d_%H-%M")
    return stamp if seed is None else f"{stamp}_seed{int(seed)}"


def allocate(
    root: Path, experiment: str, kind: str, *, seed: int | None = None
) -> tuple[Path, dict]:
    """mkdir로 충돌을 판별한다. 충돌 시 실제 로컬 UUID의 앞 8자를 붙인다."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", experiment):
        raise ValueError(f"잘못된 실험명: {experiment}")
    started = datetime.now(KST)
    base = root / experiment
    base.mkdir(parents=True, exist_ok=True)
    if base.is_symlink():
        raise ValueError(f"실험 폴더는 심볼릭 링크일 수 없습니다: {base}")
    stamp = format_run_name(started, seed)
    identity = str(uuid.uuid4())
    folder = base / stamp
    while True:
        try:
            folder.mkdir()
        except FileExistsError:
            identity = str(uuid.uuid4())
            folder = base / f"{stamp}_{identity[:8]}"
        else:
            break
    for name in ("metadata", ".hydra", "logs", "metrics"):
        (folder / name).mkdir()
    (folder / ".hydra" / f"{experiment}.yaml").symlink_to("config.yaml")
    return folder, {
        "run_id" if kind in {"train", "smoke"} else "id": identity,
        "experiment_name": experiment,
        "run_name": folder.name,
        "run_kind": kind,
        "seed": seed,
        "created": started.astimezone(KST).isoformat(timespec="milliseconds"),
    }


def training_paths(run: Path) -> None:
    """LibreYOLO가 쓰는 기본 경로를 용도별 하위 폴더에 연결한다."""
    (run / "checkpoints").mkdir()
    (run / "weights").symlink_to("checkpoints", target_is_directory=True)
    (run / "train.log").symlink_to("logs/train.log")
    (run / "metrics.jsonl").symlink_to("metrics/train.jsonl")


def split_metrics(run: Path) -> None:
    """전체 이력은 보존하고 검증한 에폭만 따로 기록한다."""
    history = run / "metrics/train.jsonl"
    if not history.is_file():
        return
    with history.open(encoding="utf-8") as stream, (history.parent / "val.jsonl").open(
        "w", encoding="utf-8"
    ) as val:
        for line in stream:
            row = json.loads(line)
            if row.get("validated"):
                values = {k: v for k, v in row.items() if not k.startswith(("train/", "lr/"))}
                val.write(json.dumps(values, ensure_ascii=False) + "\n")


def configuration(run: Path) -> Path:
    return run / ".hydra" if (run / ".hydra").is_dir() else run


def evaluation(run: Path) -> Path:
    return run / "evaluation" if (run / "metadata").is_dir() else run


def metadata(run: Path) -> Path:
    return run / "metadata" if (run / "metadata").is_dir() else run
