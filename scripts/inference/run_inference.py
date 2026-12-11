"""모델 추론 실행 진입점 (TASK-03).

모델 레지스트리에서 모델을 읽어 분할 전체를 배치 추론하고 predictions.jsonl과 latency.json을 저장한다.
"""

import json
import logging
import uuid
from pathlib import Path

import hydra
import yaml
from omegaconf import OmegaConf
from scripts._common import INFERENCE_CONFIG_PATH, interrupt_on_sigterm, setup_logging

from evaluation.baseline import get_model_spec, read_train_mlflow_run_id
from inference.models import load as load_detector
from inference.models import sha256_prefix
from inference.pipeline import measure_latency, run_dataset_inference
from training import provenance, rundir, runlog

logger = logging.getLogger(__name__)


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


def run_inference_job(config: dict, repo_dir: Path) -> Path:
    spec = get_model_spec(Path(config["registry"]), str(config["model_id"]))
    dataset_dir = Path(config["dataset_dir"])
    split = str(config["split"])
    annotation_file = dataset_dir / "annotations" / f"{split}.json"
    if not annotation_file.is_file():
        raise FileNotFoundError(f"분할 COCO JSON이 없습니다: {annotation_file}")
    image_root = _resolve_image_root(dataset_dir)

    run_dir = rundir.claim(Path(config["output_root"]), config.get("name"))
    with rundir.lock(run_dir):
        handler = runlog.attach(run_dir / "execution.log")
        try:
            (run_dir / "config.yaml").write_text(
                yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
            )
            prov = provenance.collect(dataset_dir, repo_dir)
            inf_cfg = config["inference"]
            record = {
                "schema_version": 1,
                "id": str(uuid.uuid4()),
                "name": run_dir.name,
                "type": "evaluation",
                "status": "predicting",
                "run_dir": rundir.relative_path(run_dir, repo_dir),
                "model_id": spec.model_id,
                "model": spec.model,
                "role": spec.role,
                "weights": str(spec.weights),
                "weights_sha256": spec.weights_sha256,
                "class_map": {str(k): v for k, v in spec.class_map.items()},
                "train_run_dir": str(spec.train_run_dir) if spec.train_run_dir else None,
                "train_mlflow_run_id": read_train_mlflow_run_id(spec.train_run_dir),
                "initial_baseline": spec.initial_baseline,
                "dataset": prov["dataset"],
                "dataset_source": prov["dataset_source"],
                "dataset_hash": prov["dataset_hash"],
                "split": split,
                "split_hash": prov["split_hash"],
                "annotation_file": rundir.relative_path(annotation_file, repo_dir),
                "inference": {
                    "imgsz": int(inf_cfg["imgsz"]),
                    "conf": float(inf_cfg["conf"]),
                    "iou": float(inf_cfg["iou"]),
                    "max_det": int(inf_cfg["max_det"]),
                    "batch": int(inf_cfg["batch"]),
                    "device": str(config["device"]),
                },
                "git_commit": prov["git_commit"],
                "git_branch": prov["git_branch"],
                "git_dirty": prov["git_dirty"],
                "libreyolo_version": provenance.libreyolo_version(),
                "mlflow_run_id": None,
                "predictions_sha256": None,
                "matches_sha256": None,
                "created": rundir.utc_now(),
                "finished": None,
                "error": None,
            }
            rundir.write_record(run_dir, record)

            logger.info("모델 적재: %s (%s)", spec.model_id, spec.weights)
            detector = load_detector(spec, device=str(config["device"]))
            record["inference"]["device"] = detector.device

            vis_cfg = config.get("visualize") or {}
            vis_count = int(vis_cfg.get("count", 0))
            vis_dir = (run_dir / "visualizations") if vis_count > 0 else None

            pred_path = run_dir / "predictions.jsonl"
            summary = run_dataset_inference(
                detector,
                annotation_file,
                image_root,
                pred_path,
                conf=float(inf_cfg["conf"]),
                iou=float(inf_cfg["iou"]),
                imgsz=int(inf_cfg["imgsz"]),
                max_det=int(inf_cfg["max_det"]),
                batch_size=int(inf_cfg["batch"]),
                limit=inf_cfg.get("limit"),
                visualize_dir=vis_dir,
                visualize_count=vis_count,
                visualize_conf=float(vis_cfg.get("conf", 0.25)),
            )
            record["predictions_sha256"] = sha256_prefix(pred_path, length=12)
            record["inference_summary"] = summary

            lat_cfg = config.get("latency") or {}
            if lat_cfg.get("enabled", True):
                lat_split = str(lat_cfg.get("annotation_split", "val"))
                lat_ann = dataset_dir / "annotations" / f"{lat_split}.json"
                if not lat_ann.is_file():
                    lat_ann = annotation_file
                lat_result = measure_latency(
                    detector,
                    lat_ann,
                    image_root,
                    warmup=int(lat_cfg.get("warmup", 20)),
                    num_images=int(lat_cfg.get("images", 200)),
                    conf=float(inf_cfg["conf"]),
                    iou=float(inf_cfg["iou"]),
                    imgsz=int(inf_cfg["imgsz"]),
                    max_det=int(inf_cfg["max_det"]),
                )
                (run_dir / "latency.json").write_text(
                    json.dumps(lat_result, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                logger.info(
                    "지연 측정 완료: mean=%.2f ms, p50=%.2f ms, p95=%.2f ms",
                    lat_result["mean_ms"],
                    lat_result["p50_ms"],
                    lat_result["p95_ms"],
                )

            record["status"] = "predicted"
            record["finished"] = rundir.utc_now()
            rundir.write_record(run_dir, record)
            logger.info("추론 완료: %s (%d장)", run_dir, summary["images"])
            return run_dir
        except (Exception, KeyboardInterrupt) as error:
            logger.exception("추론 실패: %s", run_dir)
            record["status"] = "failed"
            record["finished"] = rundir.utc_now()
            record["error"] = f"{type(error).__name__}: {error}"
            rundir.write_record(run_dir, record)
            raise
        finally:
            runlog.detach(handler)


@hydra.main(version_base=None, config_path=INFERENCE_CONFIG_PATH, config_name="inference")
def main(cfg):
    config = OmegaConf.to_container(cfg, resolve=True)
    setup_logging(config["log_level"], config["log_levels"])
    interrupt_on_sigterm()
    run_dir = run_inference_job(config, Path.cwd())
    logger.info("저장 경로: %s", run_dir)


if __name__ == "__main__":
    main()
