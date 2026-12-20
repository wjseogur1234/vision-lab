"""완료된 두 평가의 조건을 검증하고 지표와 탐지 사례를 비교한다."""

import logging
from pathlib import Path

from eval import qualitative as eval_qual
from eval import slices as eval_slices
from eval.inputs import index_predictions, read_run_predictions
from tracking import layout, rundir
from tracking.schema import BEST_CONF_KEYS, COCO_KEYS, FIXED_KEYS, LATENCY_KEYS, NEGATIVE_KEYS
from utils.file_io import read_csv, read_json, write_json

logger = logging.getLogger(__name__)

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


def _latency_skip_reason(a: dict | None, b: dict | None) -> str | None:
    """이전 실행처럼 측정 조건을 확인할 수 없으면 지연 비교만 제외한다."""
    if not a or not b:
        return "지연 측정 결과가 없습니다."
    keys = ("device", "batch", "warmup", "images", "annotation_split", "sample_sha256")
    missing = [key for key in keys if any(row.get(key) in (None, "", "unknown") for row in (a, b))]
    if missing:
        return f"지연 측정 조건 누락: {', '.join(missing)}"
    different = [key for key in keys if a[key] != b[key]]
    if different:
        return f"지연 측정 조건 불일치: {', '.join(different)}"
    return None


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
            "run_id": info.get("run_id") or info.get("id"),
            "source_model": info.get("source_model"),
            "evaluation_protocol": info.get("protocol"),
            "dataset_version": info.get("dataset_info"),
            "configuration": str(layout.configuration(directory) / "config.yaml"),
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

    skip_reason = _latency_skip_reason(latency_a, latency_b)
    if skip_reason:
        result["latency_skip_reason"] = skip_reason
        logger.info("지연 시간 비교 제외: %s", skip_reason)
    else:
        result["latency"] = section_cmp(latency_a, latency_b, LATENCY_KEYS)

    subsets_a = metrics_a.get("subsets")
    subsets_b = metrics_b.get("subsets")
    if isinstance(subsets_a, dict) and isinstance(subsets_b, dict):
        result["subsets"] = {
            name: compare_detection(subsets_a[name], subsets_b[name])
            for name in sorted(subsets_a.keys() & subsets_b.keys())
        }

    return result


def load_completed_run(run_dir: Path) -> tuple[dict, dict, dict | None]:
    """유효하고 완료된 평가 Run의 run.json·metrics.json·latency.json을 읽는다."""
    info = rundir.read_record(run_dir)
    if info.get("kind", "eval") != "eval" or info.get("status") != "completed":
        raise ValueError(
            f"완료되지 않은 평가 Run은 비교할 수 없습니다: {run_dir} (status={info.get('status')})"
        )
    if info.get("experiment_status") == "invalid":
        raise ValueError(f"invalid 처리된 평가 Run은 비교할 수 없습니다: {run_dir}")
    metrics = read_json(layout.evaluation(run_dir) / "metrics.json")
    lat_path = run_dir / "profiling/latency.json"
    if not lat_path.is_file():
        lat_path = run_dir / "latency.json"
    latency = read_json(lat_path) if lat_path.is_file() else None
    return info, metrics, latency


def load_comparison_rows(
    run_dir: Path, record: dict, coco_doc: dict
) -> list[dict]:
    """예측과 COCO의 대응을 검증하고 이미지별 집계를 읽는다."""
    predictions = read_run_predictions(run_dir, record)
    index_predictions(coco_doc, predictions, model_id=record["model_id"])
    return read_csv(layout.evaluation(run_dir) / "per_image.csv")


def compare_runs(
    run_a_dir: Path,
    run_b_dir: Path,
    *,
    dataset_dir: Path,
    output_root: Path = Path("outputs/data/val/compare"),
    max_improved: int = 10,
    max_degraded: int = 10,
) -> Path:
    """두 평가 Run의 정량·slice 비교와 개선·저하 사례 목록을 생성한다."""
    run_a_dir = Path(run_a_dir)
    run_b_dir = Path(run_b_dir)
    info_a, metrics_a, lat_a = load_completed_run(run_a_dir)
    info_b, metrics_b, lat_b = load_completed_run(run_b_dir)

    for key in ("annotation_sha256", "protocol"):
        if info_a.get(key) != info_b.get(key):
            raise ValueError(f"평가 조건이 다릅니다: {key}")
    comparison = compare_metrics(
        run_a_dir,
        run_b_dir,
        metrics_a,
        metrics_b,
        run_a_info=info_a,
        run_b_info=info_b,
        latency_a=lat_a,
        latency_b=lat_b,
    )

    select_cases = max_improved > 0 or max_degraded > 0
    ann_path = Path(dataset_dir) / "annotations" / f"{info_a['split']}.json"
    if select_cases and not ann_path.is_file():
        # 결과 폴더를 만들기 전에 멈춘다.
        raise FileNotFoundError(f"개선·저하 사례를 고를 정답 파일이 없습니다: {ann_path}")

    def key(folder, record):
        if record.get("experiment_name"):
            return f"{folder.name}_{record['id'][:8]}"
        return folder.name

    out_dir = Path(output_root) / f"{key(run_a_dir, info_a)}__{key(run_b_dir, info_b)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if (layout.evaluation(run_a_dir) / "slices.csv").is_file() and (layout.evaluation(run_b_dir) / "slices.csv").is_file():
        eval_slices.compute_slices_delta(
            layout.evaluation(run_a_dir) / "slices.csv",
            layout.evaluation(run_b_dir) / "slices.csv",
            out_dir / "slices_delta.csv",
        )

    if select_cases:
        coco_doc = read_json(ann_path)
        # 키 이름은 이전 결과와 맞춘다. 이미지는 그리지 않고 사례 목록만 남긴다.
        comparison["side_by_side"] = eval_qual.select_comparisons(
            load_comparison_rows(run_a_dir, info_a, coco_doc),
            load_comparison_rows(run_b_dir, info_b, coco_doc),
            max_improved=max_improved,
            max_degraded=max_degraded,
        )

    write_json(out_dir / "comparison.json", comparison)

    logger.info(
        "비교 완료: %s (ΔAP50-95=%s, ΔRecall=%s, ΔFN=%s)",
        out_dir,
        comparison["coco"]["AP50-95"]["delta"],
        comparison["fixed"]["recall"]["delta"],
        comparison["fixed"]["fn"]["delta"],
    )
    return out_dir
