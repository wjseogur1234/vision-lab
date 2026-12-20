"""모델 레지스트리를 검증하고 추론에 사용한 모델의 출처를 정리한다."""

import re
from pathlib import Path

from infer.schema import ModelSpec
from tracking.rundir import read_record
from tracking.schema import ALLOWED_MODEL_ROLES as VALID_ROLES
from utils.file_io import read_yaml, sha256_file


def load_registry(path: Path) -> tuple[str | None, dict[str, ModelSpec]]:
    """configs/eval/models.yaml을 읽어 (current_best, {model_id: ModelSpec})를 반환한다."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"모델 레지스트리가 없습니다: {path}")
    raw = read_yaml(path) or {}
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), dict):
        raise TypeError(f"모델 레지스트리 형식이 잘못되었습니다: {path}")

    current_best = raw.get("current_best")
    specs: dict[str, ModelSpec] = {}
    for model_id, entry in raw["models"].items():
        if not isinstance(entry, dict):
            raise TypeError(f"모델 항목은 매핑이어야 합니다: {model_id}")
        role = str(entry["role"])
        if role not in VALID_ROLES:
            raise ValueError(f"허용되지 않는 model role({role}): {model_id}")
        class_map = {int(k): int(v) for k, v in entry["class_map"].items()}
        train_run_dir = Path(entry["train_run_dir"]) if entry.get("train_run_dir") else None
        specs[str(model_id)] = ModelSpec(
            model_id=str(model_id),
            model=str(entry["model"]),
            role=role,
            weights=Path(entry["weights"]),
            weights_sha256=str(entry["weights_sha256"]),
            class_map=class_map,
            train_run_dir=train_run_dir,
            initial_baseline=entry.get("initial_baseline"),
            logged_model_id=entry.get("logged_model_id"),
            registry_version=str(entry["registry_version"]) if entry.get("registry_version") is not None else None,
        )

    if current_best is not None and current_best not in specs:
        raise ValueError(f"current_best가 레지스트리에 없습니다: {current_best}")
    for spec in specs.values():
        if spec.initial_baseline is not None and spec.initial_baseline not in specs:
            raise ValueError(
                f"{spec.model_id}의 initial_baseline({spec.initial_baseline})이 레지스트리에 없습니다."
            )
    return current_best, specs


def get_model_spec(registry_path: Path, model_id: str) -> ModelSpec:
    _, specs = load_registry(registry_path)
    if model_id not in specs:
        raise KeyError(f"모델 ID를 레지스트리에서 찾을 수 없습니다: {model_id}")
    return specs[model_id]


def _training_record(run_dir: Path | None) -> dict:
    if run_dir is None:
        return {}
    try:
        return read_record(run_dir)
    except (OSError, TypeError, ValueError):
        return {}


def model_source(spec: ModelSpec) -> dict:
    """등록한 파일과 실제 체크포인트를 대조하고 전체 SHA-256을 보존한다."""
    path = spec.weights.resolve(strict=True)
    digest = sha256_file(path)
    if not spec.weights_sha256 or not digest.startswith(spec.weights_sha256):
        raise ValueError(f"모델 가중치 해시 불일치: {path}")
    record = {}
    if spec.train_run_dir:
        record = read_record(spec.train_run_dir)
        if not path.is_relative_to(spec.train_run_dir.resolve()):
            raise ValueError(f"학습 실행에 속하지 않은 체크포인트: {path}")
    step = re.fullmatch(r"model([0-9]+)\.pt", path.name)
    return {
        "type": "local" if record else "external",
        "run_id": record.get("run_id"),
        "run_name": record.get("run_name"),
        "checkpoint": path.name,
        "checkpoint_path": str(spec.weights),
        "step": int(step[1]) if step else None,
        "sha256": digest,
        "registry_version": spec.registry_version,
    }


def prediction_model_fields(spec: ModelSpec) -> dict:
    """학습 기록은 한 번만 읽는다. 모델 ID는 레지스트리 값을 우선한다."""
    record = _training_record(spec.train_run_dir)
    logged_model_id = spec.logged_model_id or record.get("logged_model_id")
    train_id = record.get("mlflow_run_id")
    return {
        "model_id": spec.model_id,
        "model": spec.model,
        "role": spec.role,
        "weights": str(spec.weights),
        "weights_sha256": spec.weights_sha256,
        "class_map": {str(k): v for k, v in spec.class_map.items()},
        "train_run_dir": str(spec.train_run_dir) if spec.train_run_dir else None,
        "train_mlflow_run_id": str(train_id) if train_id else None,
        "logged_model_id": str(logged_model_id) if logged_model_id else None,
        "registry_version": spec.registry_version,
        "initial_baseline": spec.initial_baseline,
    }
