"""완료된 두 평가의 조건을 검증하고 지표와 탐지 사례를 비교한다."""

import logging
from pathlib import Path

from data.dataset_input import resolve_image_root
from eval import qualitative as eval_qual
from eval import slices as eval_slices
from eval.inputs import index_predictions, read_run_predictions
from tracking import rundir
from tracking.schema import BEST_CONF_KEYS, COCO_KEYS, FIXED_KEYS, LATENCY_KEYS, NEGATIVE_KEYS
from utils.file_io import read_csv, read_json, read_jsonl, write_json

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


def load_completed_run(run_dir: Path) -> tuple[dict, dict, dict | None]:
    """유효하고 완료된 평가 Run의 run.json·metrics.json·latency.json을 읽는다."""
    info = rundir.read_record(run_dir)
    if info.get("status") != "completed":
        raise ValueError(
            f"완료되지 않은 평가 Run은 비교할 수 없습니다: {run_dir} (status={info.get('status')})"
        )
    if info.get("experiment_status") == "invalid":
        raise ValueError(f"invalid 처리된 평가 Run은 비교할 수 없습니다: {run_dir}")
    metrics = read_json(run_dir / "metrics.json")
    lat_path = run_dir / "latency.json"
    latency = read_json(lat_path) if lat_path.is_file() else None
    return info, metrics, latency


def load_run_artifacts(
    run_dir: Path, record: dict, coco_doc: dict
) -> tuple[list, list[dict], list[dict]]:
    """나란히 비교에 필요한 predictions·per_image·matches를 읽는다."""
    predictions = read_run_predictions(run_dir, record)
    index_predictions(coco_doc, predictions, model_id=record["model_id"])
    return (
        predictions,
        read_csv(run_dir / "per_image.csv"),
        read_jsonl(run_dir / "matches.jsonl"),
    )


def compare_runs(
    run_a_dir: Path,
    run_b_dir: Path,
    *,
    dataset_dir: Path,
    output_root: Path = Path("outputs/runs/detect/eval/compare"),
    save_case_images: bool = False,
    max_improved: int = 10,
    max_degraded: int = 10,
) -> Path:
    """두 평가 Run의 정량·slice·나란히 비교 결과를 생성한다."""
    run_a_dir = Path(run_a_dir)
    run_b_dir = Path(run_b_dir)
    info_a, metrics_a, lat_a = load_completed_run(run_a_dir)
    info_b, metrics_b, lat_b = load_completed_run(run_b_dir)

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

    out_dir = Path(output_root) / f"{run_a_dir.name}__{run_b_dir.name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if (run_a_dir / "slices.csv").is_file() and (run_b_dir / "slices.csv").is_file():
        eval_slices.compute_slices_delta(
            run_a_dir / "slices.csv",
            run_b_dir / "slices.csv",
            out_dir / "slices_delta.csv",
        )

    if max_improved > 0 or max_degraded > 0:
        split = str(info_a["split"])
        ann_path = Path(dataset_dir) / "annotations" / f"{split}.json"
        if ann_path.is_file():
            coco_doc = read_json(ann_path)
            preds_a, per_a, matches_a = load_run_artifacts(run_a_dir, info_a, coco_doc)
            preds_b, per_b, matches_b = load_run_artifacts(run_b_dir, info_b, coco_doc)
            comparison["side_by_side"] = eval_qual.render_side_by_side_comparisons(
                coco_doc,
                preds_a,
                preds_b,
                per_a,
                per_b,
                matches_a,
                matches_b,
                resolve_image_root(Path(dataset_dir)),
                out_dir / "side_by_side",
                label_a=str(info_a["model_id"]),
                label_b=str(info_b["model_id"]),
                save_images=save_case_images,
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
