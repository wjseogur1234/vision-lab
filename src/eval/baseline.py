"""모델 레지스트리, 기준선 비교 조건 검증 및 Δ 계산 모듈 (TASK-02)."""

from pathlib import Path

from eval.schema import BEST_CONF_KEYS, COCO_KEYS, FIXED_KEYS, LATENCY_KEYS, NEGATIVE_KEYS
from infer.schema import ModelSpec
from utils.file_io import read_json, read_yaml
from utils.tracking_schema import ALLOWED_MODEL_ROLES as VALID_ROLES

COMPARABLE_CONDITION_KEYS = (
    "dataset",
    "dataset_hash",
    "split",
    "split_hash",
    "imgsz",
    "conf",
    "iou",
    "max_det",
    "conf_fixed",
    "iou_match",
)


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


def _read_train_record_field(train_run_dir: Path | None, field: str) -> str | None:
    if train_run_dir is None:
        return None
    record_path = Path(train_run_dir) / "run.json"
    if not record_path.is_file():
        return None
    try:
        record = read_json(record_path)
    except (OSError, ValueError):
        return None
    val = record.get(field) if isinstance(record, dict) else None
    return str(val) if val else None


def read_train_mlflow_run_id(train_run_dir: Path | None) -> str | None:
    """학습 실행 폴더의 run.json에서 mlflow_run_id를 읽는다."""
    return _read_train_record_field(train_run_dir, "mlflow_run_id")


def read_train_logged_model_id(train_run_dir: Path | None) -> str | None:
    """학습 실행 폴더의 run.json에서 logged_model_id를 읽는다."""
    return _read_train_record_field(train_run_dir, "logged_model_id")


def check_comparable(metrics_a: dict, metrics_b: dict) -> None:
    """두 평가 결과의 고정 평가 조건이 모두 일치하는지 검사한다(EV-8). 다르면 예외를 낸다."""
    cond_a = metrics_a.get("conditions")
    cond_b = metrics_b.get("conditions")
    if not isinstance(cond_a, dict) or not isinstance(cond_b, dict):
        raise TypeError("metrics.json에 conditions 항목이 없습니다.")

    diffs: list[str] = []
    for key in COMPARABLE_CONDITION_KEYS:
        val_a = cond_a.get(key)
        val_b = cond_b.get(key)
        if val_a != val_b:
            diffs.append(f"{key}: {val_a!r} != {val_b!r}")
    if diffs:
        raise ValueError("평가 조건이 달라 비교할 수 없습니다: " + "; ".join(diffs))


def _delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round(float(b) - float(a), 6)


def compare_metrics(
    run_a_dir: Path,
    run_b_dir: Path,
    metrics_a: dict,
    metrics_b: dict,
    *,
    run_a_info: dict | None = None,
    run_b_info: dict | None = None,
    latency_a: dict | None = None,
    latency_b: dict | None = None,
) -> dict:
    """run-A(기준) 대비 run-B(비교 대상)의 변화량(Δ = B - A)을 계산한다."""
    check_comparable(metrics_a, metrics_b)

    def run_summary(directory: Path, info: dict | None) -> dict:
        info = info or {}
        return {
            "dir": str(directory),
            "name": info.get("name", directory.name),
            "model_id": info.get("model_id"),
            "role": info.get("role"),
        }

    def section_cmp(sec_a: dict, sec_b: dict, keys: tuple[str, ...]) -> dict:
        out = {}
        for key in keys:
            a, b = sec_a.get(key), sec_b.get(key)
            out[key] = {"a": a, "b": b, "delta": _delta(a, b)}
        return out

    def compare_detection(a: dict, b: dict) -> dict:
        return {
            "coco": section_cmp(a.get("coco", {}), b.get("coco", {}), COCO_KEYS),
            "fixed": section_cmp(a.get("fixed", {}), b.get("fixed", {}), FIXED_KEYS),
        }

    result: dict = {
        "schema_version": 1,
        "run_a": run_summary(run_a_dir, run_a_info),
        "run_b": run_summary(run_b_dir, run_b_info),
        "conditions_matched": True,
        "conditions": metrics_a["conditions"],
        **compare_detection(metrics_a, metrics_b),
        "best_conf": section_cmp(
            metrics_a.get("best_conf", {}), metrics_b.get("best_conf", {}), BEST_CONF_KEYS
        ),
        "negatives": section_cmp(
            metrics_a.get("negatives", {}), metrics_b.get("negatives", {}), NEGATIVE_KEYS
        ),
    }

    if latency_a and latency_b:
        result["latency"] = section_cmp(latency_a, latency_b, LATENCY_KEYS)

    subsets_a = metrics_a.get("subsets")
    subsets_b = metrics_b.get("subsets")
    if isinstance(subsets_a, dict) and isinstance(subsets_b, dict):
        result["subsets"] = {
            name: compare_detection(subsets_a[name], subsets_b[name])
            for name in sorted(subsets_a.keys() & subsets_b.keys())
        }

    return result
