"""두 평가 Run을 동일 조건으로 비교하는 진입점 (TASK-02, 06, 07)."""

import csv
import json
import logging
from pathlib import Path

import hydra
import yaml
from omegaconf import OmegaConf
from scripts._common import EVAL_CONFIG_PATH, setup_logging

from evaluation.baseline import compare_metrics
from evaluation.qualitative import render_side_by_side_comparisons
from evaluation.slices import compute_slices_delta
from inference.schema import read_predictions_jsonl

logger = logging.getLogger(__name__)


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _resolve_image_root(dataset_dir: Path) -> Path:
    meta_path = dataset_dir / "metadata.yaml"
    if meta_path.is_file():
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
        if meta.get("image_root") and Path(meta["image_root"]).is_dir():
            return Path(meta["image_root"])
    images_dir = dataset_dir / "images"
    if images_dir.is_dir():
        return images_dir
    return Path("data/raw")


def compare_runs(
    run_a_dir: Path,
    run_b_dir: Path,
    *,
    dataset_dir: Path,
    output_root: Path = Path("outputs/eval/compare"),
    max_improved: int = 10,
    max_degraded: int = 10,
) -> Path:
    run_a_dir = Path(run_a_dir)
    run_b_dir = Path(run_b_dir)
    info_a = json.loads((run_a_dir / "run.json").read_text(encoding="utf-8"))
    info_b = json.loads((run_b_dir / "run.json").read_text(encoding="utf-8"))
    if info_a.get("status") != "completed" or info_b.get("status") != "completed":
        raise ValueError(
            f"완료되지 않은 평가 Run은 비교할 수 없습니다: "
            f"A={info_a.get('status')}, B={info_b.get('status')}"
        )
    if info_a.get("experiment_status") == "invalid" or info_b.get("experiment_status") == "invalid":
        raise ValueError("invalid 처리된 평가 Run은 비교할 수 없습니다.")

    metrics_a = json.loads((run_a_dir / "metrics.json").read_text(encoding="utf-8"))
    metrics_b = json.loads((run_b_dir / "metrics.json").read_text(encoding="utf-8"))
    lat_a = (
        json.loads((run_a_dir / "latency.json").read_text(encoding="utf-8"))
        if (run_a_dir / "latency.json").is_file()
        else None
    )
    lat_b = (
        json.loads((run_b_dir / "latency.json").read_text(encoding="utf-8"))
        if (run_b_dir / "latency.json").is_file()
        else None
    )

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
    (out_dir / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if (run_a_dir / "slices.csv").is_file() and (run_b_dir / "slices.csv").is_file():
        compute_slices_delta(
            run_a_dir / "slices.csv",
            run_b_dir / "slices.csv",
            out_dir / "slices_delta.csv",
        )

    if max_improved > 0 or max_degraded > 0:
        split = str(info_a["split"])
        ann_path = Path(dataset_dir) / "annotations" / f"{split}.json"
        if ann_path.is_file():
            coco_doc = json.loads(ann_path.read_text(encoding="utf-8"))
            preds_a = read_predictions_jsonl(run_a_dir / "predictions.jsonl")
            preds_b = read_predictions_jsonl(run_b_dir / "predictions.jsonl")
            per_a = _read_csv(run_a_dir / "per_image.csv")
            per_b = _read_csv(run_b_dir / "per_image.csv")
            matches_a = _read_jsonl(run_a_dir / "matches.jsonl")
            matches_b = _read_jsonl(run_b_dir / "matches.jsonl")
            image_root = _resolve_image_root(Path(dataset_dir))
            saved = render_side_by_side_comparisons(
                coco_doc,
                preds_a,
                preds_b,
                per_a,
                per_b,
                matches_a,
                matches_b,
                image_root,
                out_dir / "side_by_side",
                label_a=str(info_a["model_id"]),
                label_b=str(info_b["model_id"]),
                max_improved=max_improved,
                max_degraded=max_degraded,
            )
            comparison["side_by_side"] = saved
            (out_dir / "comparison.json").write_text(
                json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

    logger.info(
        "비교 완료: %s (ΔAP50-95=%s, ΔRecall=%s, ΔFN=%s)",
        out_dir,
        comparison["coco"]["AP50-95"]["delta"],
        comparison["fixed"]["recall"]["delta"],
        comparison["fixed"]["fn"]["delta"],
    )
    return out_dir


@hydra.main(version_base=None, config_path=EVAL_CONFIG_PATH, config_name="compare")
def main(cfg):
    config = OmegaConf.to_container(cfg, resolve=True)
    setup_logging(config["log_level"], config["log_levels"])
    if not config.get("run_a") or not config.get("run_b"):
        raise ValueError("run_a와 run_b를 모두 지정하세요.")
    compare_runs(
        Path(config["run_a"]),
        Path(config["run_b"]),
        dataset_dir=Path(config["dataset_dir"]),
        output_root=Path(config["output_root"]),
        max_improved=int(config.get("max_improved", 10)),
        max_degraded=int(config.get("max_degraded", 10)),
    )


if __name__ == "__main__":
    main()
