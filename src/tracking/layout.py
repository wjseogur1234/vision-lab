"""작업별 루트에서 한국 시각으로 실행 폴더를 확보한다."""

import re
import uuid
from datetime import datetime, timedelta
from functools import cache
from pathlib import Path
from zoneinfo import ZoneInfo

from tracking import run_identity
from utils.file_io import read_yaml

KST = ZoneInfo("Asia/Seoul")
STAMP = run_identity.STAMP
mlflow_run_name = run_identity.mlflow_run_name


def token(value: object) -> str:
    text = re.sub(r"[-_\s]+", "-", str(value).strip().lower())
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", text):
        raise ValueError(f"실험명 구성 요소를 확인하세요: {value!r}")
    return text


# 숫자만 다른 분할이나 검수본도 서로 다른 릴리스다. 약칭은 실험 표시에만 쓴다.
DATASET_ALIASES = {
    "detect-person-all-640": "mix-legacy",
    "multisource-person-long640-filtered-s2-v1": "mix-f1",
    "aihub110-person-100k-long640-filtered-s2-v1": "110-f1",
    "aihub110-person-100k-long640-reviewed-s2-v1": "110-r1",
    "aihub110-person-100k-long640-reviewed-s2-v2": "110-r2",
    "aihub110-person-100k-long640-reviewed-s3-v1": "110-r1-s3",
    "aihub110-person-100k-long640-s2-v1": "110-640-s2",
    "aihub110-person-100k-long640-s3-v1": "110-640-s3",
    "aihub110-person-100k-s2-v1": "110-orig-s2",
    "aihub110-person-100k-s3-v1": "110-orig-s3",
    "aihub101-person-s2-location-v1": "101-s2",
    "aihub101-person-s3-location-v1": "101-s3",
}


@cache
def _release_names() -> tuple[dict, dict]:
    """이전 데이터셋 이름과 버전 정보는 프로젝트 등록 목록에서 가져온다."""
    if len(set(DATASET_ALIASES.values())) != len(DATASET_ALIASES):
        raise ValueError("데이터셋 실험 약칭 중복")
    names = {name: name for name in DATASET_ALIASES}
    identities = {}
    path = Path(__file__).resolve().parents[2] / "data/registry/datasets.yaml"
    if path.is_file():
        for row in read_yaml(path)["releases"]:
            name = row.get("canonical_name")
            if name not in DATASET_ALIASES or row["profile"] != "full" or row["status"] != "verified":
                continue
            identities[name] = row["identity"]
            for ref in row["aliases"]:
                if names.setdefault(ref, name) != name:
                    raise ValueError(f"데이터셋 별칭 충돌: {ref}")
    return names, identities


def experiment_tags(name: str, kind: str) -> dict[str, str]:
    """자동 실험명에 대응하는 고정 정보만 기록한다. 연구 목적은 Run마다 다르다."""
    prefix = kind + "_"
    if not name.startswith(prefix):
        return {}
    alias = name[len(prefix):]
    dataset = next((ds for ds, short in DATASET_ALIASES.items() if short == alias), None)
    if not dataset:
        return {}
    tags = {"dataset.alias": alias, "dataset.name": dataset}
    _, identities = _release_names()
    if identity := identities.get(dataset):
        tags["dataset.version"] = f"v{identity['release']}"
        for key in ("source", "variant", "resolution", "split_tag"):
            if value := identity[key]:
                if key == "resolution":
                    value = str(value).removeprefix("long")
                tags[f"dataset.{key}"] = value
    return tags


def experiment_name(
    config: dict, kind: str, *, dataset: str, model: str | None = None, role: str | None = None
) -> str:
    """작업과 데이터셋으로 묶는다. 모델, 연구 목적과 평가 조건은 Run에 남긴다."""
    tracking = config.get("tracking") or {}
    names, _ = _release_names()
    for explicit in (config.get("experiment_name"), tracking.get("experiment")):
        if explicit is not None and str(explicit).strip():
            custom = str(explicit).strip()
            reserved = experiment_tags(custom, kind).get("dataset.name")
            if reserved and names.get(token(dataset)) != reserved:
                raise ValueError(f"다른 데이터셋의 실험명입니다: {custom}")
            return custom

    ref = token(dataset)
    canonical = names.get(ref, ref)
    alias = DATASET_ALIASES.get(canonical, canonical)
    if canonical not in DATASET_ALIASES and alias in DATASET_ALIASES.values():
        raise ValueError(f"예약된 실험 약칭입니다. 데이터셋 전체 이름을 사용하세요: {ref}")
    result = f"{token(kind)}_{alias}"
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
