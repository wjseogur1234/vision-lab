"""정량·Slice·정성 평가 및 MLflow 기록 실행 진입점 (TASK-02, 04, 06, 07, 08)."""

import hashlib
import json
import logging
from pathlib import Path

import hydra
import yaml
from omegaconf import OmegaConf
from scripts._common import EVAL_CONFIG_PATH, interrupt_on_sigterm, setup_logging
from scripts.inference.run_inference import run_inference_job

from evaluation import metrics as eval_metrics
from evaluation import qualitative as eval_qual
from evaluation import slices as eval_slices
from evaluation import tracking as eval_tracking
from inference.schema import read_predictions_jsonl
from training import rundir, runlog

logger = logging.getLogger(__name__)


def _sha256_prefix(path: Path, length: int = 12) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def _make_grid(start: float, end: float, step: float) -> list[float]:
    values: list[float] = []
    cur = start
    while cur <= end + 1e-9:
        values.append(round(cur, 4))
        cur += step
    return values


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


def _load_test_subsets(dataset_dir: Path, split: str) -> dict[str, dict] | None:
    if split != "test":
        return None
    ann_dir = dataset_dir / "annotations"
    subsets: dict[str, dict] = {}
    for path in sorted(ann_dir.glob("test-*.json")):
        subsets[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return subsets or None


def run_evaluation_job(config: dict, repo_dir: Path) -> Path:
    tracking_cfg = config["tracking"]
    tracking_kind = str(tracking_cfg["kind"])

    description = ""
    if tracking_kind == "mlflow":
        desc_cfg = tracking_cfg["description"]
        description = eval_tracking.build_description(
            objective=str(desc_cfg.get("objective") or ""),
            hypothesis=str(desc_cfg.get("hypothesis") or ""),
            changes=str(desc_cfg.get("changes") or ""),
            baseline_ref=str(desc_cfg.get("baseline_ref") or ""),
        )
        eval_tracking.validate_description(description)

    if config.get("run_dir"):
        run_dir = Path(config["run_dir"])
        if not run_dir.is_dir():
            raise FileNotFoundError(f"평가 실행 폴더가 없습니다: {run_dir}")
    else:
        inf_config = {
            "log_level": config["log_level"],
            "log_levels": config["log_levels"],
            "registry": config["registry"],
            "model_id": config["model_id"],
            "dataset": config["dataset"],
            "dataset_dir": config["dataset_dir"],
            "split": config["split"],
            "output_root": config["output_root"],
            "name": config.get("name"),
            "device": config["device"],
            "inference": config["inference"],
            "latency": config["latency"],
            "visualize": {"count": 0, "conf": 0.25},
        }
        run_dir = run_inference_job(inf_config, repo_dir)

    with rundir.lock(run_dir):
        handler = runlog.attach(run_dir / "execution.log")
        record = rundir.read_record(run_dir)
        record["status"] = "evaluating"
        rundir.write_record(run_dir, record)

        eval_cfg = config["eval"]
        conf_fixed = float(eval_cfg["conf_fixed"])
        iou_match = float(eval_cfg["iou_match"])
        conf_grid = _make_grid(
            float(eval_cfg["conf_sweep_start"]),
            float(eval_cfg["conf_sweep_end"]),
            float(eval_cfg["conf_sweep_step"]),
        )
        iou_grid = _make_grid(
            float(eval_cfg["iou_sweep_start"]),
            float(eval_cfg["iou_sweep_end"]),
            float(eval_cfg["iou_sweep_step"]),
        )
        conf_sweep_spec = (
            f"{eval_cfg['conf_sweep_start']}:{eval_cfg['conf_sweep_end']}:{eval_cfg['conf_sweep_step']}"
        )
        iou_sweep_spec = (
            f"{eval_cfg['iou_sweep_start']}:{eval_cfg['iou_sweep_end']}:{eval_cfg['iou_sweep_step']}"
        )

        metadata_build_hash = None
        metrics_out = None
        latency_data = None
        try:
            dataset_dir = Path(config["dataset_dir"])
            split = str(record["split"])
            annotation_path = repo_dir / record["annotation_file"]
            if not annotation_path.is_file():
                annotation_path = dataset_dir / "annotations" / f"{split}.json"
            coco_doc = json.loads(annotation_path.read_text(encoding="utf-8"))

            pred_path = run_dir / "predictions.jsonl"
            if not pred_path.is_file():
                raise FileNotFoundError(f"predictions.jsonl이 없습니다: {pred_path}")
            predictions = read_predictions_jsonl(pred_path)

            latency_path = run_dir / "latency.json"
            if latency_path.is_file():
                latency_data = json.loads(latency_path.read_text(encoding="utf-8"))

            # config.yaml을 최종 평가 설정으로 갱신 저장
            (run_dir / "config.yaml").write_text(
                yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
            )

            inf_rec = record["inference"]
            conditions = {
                "dataset": record["dataset"],
                "dataset_hash": record["dataset_hash"],
                "split": split,
                "split_hash": record["split_hash"],
                "imgsz": int(inf_rec["imgsz"]),
                "conf": float(inf_rec["conf"]),
                "iou": float(inf_rec["iou"]),
                "max_det": int(inf_rec["max_det"]),
            }

            override_best = eval_cfg.get("override_best_conf")
            if split == "test" and override_best is None:
                logger.warning("test 평가에 override_best_conf가 지정되지 않았습니다.")

            subset_docs = _load_test_subsets(dataset_dir, split)

            logger.info("정량 평가 시작: %s (%s, %s)", run_dir, record["model_id"], split)
            metrics_out, per_image_rows, match_records = eval_metrics.evaluate_predictions(
                coco_doc,
                predictions,
                run_dir,
                conditions=conditions,
                model_id=str(record["model_id"]),
                conf_fixed=conf_fixed,
                iou_match=iou_match,
                conf_grid=conf_grid,
                iou_grid=iou_grid,
                override_best_conf=float(override_best) if override_best is not None else None,
                subset_docs=subset_docs,
            )
            record["matches_sha256"] = _sha256_prefix(run_dir / "matches.jsonl", length=12)

            # Slice 평가 (메타데이터가 있을 때)
            metadata_by_file = None
            meta_dir_cfg = config.get("metadata_dir")
            if meta_dir_cfg:
                metadata_dir = Path(meta_dir_cfg)
                if (metadata_dir / "build.json").is_file():
                    build_info = eval_slices.verify_metadata_build(metadata_dir, dataset_dir)
                    metadata_build_hash = _sha256_prefix(metadata_dir / "build.json", length=12)
                    metadata_by_file = eval_slices.load_split_metadata(metadata_dir, split)
                    logger.info(
                        "Slice 평가 시작: %s (metadata=%d행, raw_meta=%s)",
                        run_dir,
                        len(metadata_by_file),
                        build_info.get("raw_meta"),
                    )
                    eval_slices.evaluate_slices(
                        coco_doc,
                        predictions,
                        per_image_rows,
                        metadata_by_file,
                        low_sample_threshold=int(eval_cfg.get("low_sample_threshold", 50)),
                        output_csv=run_dir / "slices.csv",
                    )

            # 정성 사례 자동 선별 및 시각화
            cases_per_type = int(eval_cfg.get("qualitative_cases_per_type", 20))
            if cases_per_type > 0:
                image_root = _resolve_image_root(dataset_dir)
                logger.info("정성 사례 선별 시작: 유형별 최대 %d장", cases_per_type)
                eval_qual.select_and_render_cases(
                    coco_doc,
                    predictions,
                    per_image_rows,
                    match_records,
                    image_root,
                    run_dir / "qualitative",
                    model_id=str(record["model_id"]),
                    cases_per_type=cases_per_type,
                    seed=int(eval_cfg.get("qualitative_seed", 0)),
                    metadata_by_file=metadata_by_file,
                    filter_key=eval_cfg.get("qualitative_filter_key"),
                    filter_value=eval_cfg.get("qualitative_filter_value"),
                )

            record["status"] = "completed"
            record["finished"] = rundir.utc_now()
            record["error"] = None
            rundir.write_record(run_dir, record)

            if tracking_kind == "mlflow":
                tags = eval_tracking.build_evaluation_tags(
                    record,
                    experiment_objective=str(tracking_cfg["experiment_objective"]),
                    change_target=str(tracking_cfg["change_target"]),
                    change_method=str(tracking_cfg["change_method"]),
                    baseline_run_id=tracking_cfg.get("baseline_run_id"),
                    experiment_status="valid",
                )
                params = eval_tracking.build_evaluation_params(
                    record,
                    conf_fixed=conf_fixed,
                    iou_match=iou_match,
                    conf_sweep_spec=conf_sweep_spec,
                    iou_sweep_spec=iou_sweep_spec,
                    metadata_build_hash=metadata_build_hash,
                )
                mlflow_run_id = eval_tracking.log_evaluation_run(
                    tracking_uri=str(tracking_cfg["uri"]),
                    experiment_name=str(tracking_cfg["experiment"]),
                    run_dir=run_dir,
                    record=record,
                    metrics=metrics_out,
                    latency=latency_data,
                    description=description,
                    tags=tags,
                    params=params,
                    log_artifacts=bool(tracking_cfg.get("log_artifacts", True)),
                    failed=False,
                )
                record["mlflow_run_id"] = mlflow_run_id
                rundir.write_record(run_dir, record)

            coco_s = metrics_out["coco"]
            fixed_s = metrics_out["fixed"]
            logger.info(
                "평가 완료: %s | AP50-95=%.4f AP50=%.4f | P=%.4f R=%.4f F1=%.4f (FN=%d FP=%d)",
                run_dir,
                coco_s.get("AP50-95") or 0.0,
                coco_s.get("AP50") or 0.0,
                fixed_s.get("precision") or 0.0,
                fixed_s.get("recall") or 0.0,
                fixed_s.get("f1") or 0.0,
                fixed_s.get("fn") or 0,
                fixed_s.get("fp") or 0,
            )
            return run_dir
        except (Exception, KeyboardInterrupt) as error:
            logger.exception("평가 실패: %s", run_dir)
            record["status"] = "failed"
            record["finished"] = rundir.utc_now()
            record["error"] = f"{type(error).__name__}: {error}"
            rundir.write_record(run_dir, record)
            if tracking_kind == "mlflow":
                try:
                    tags = eval_tracking.build_evaluation_tags(
                        record,
                        experiment_objective=str(tracking_cfg["experiment_objective"]),
                        change_target=str(tracking_cfg["change_target"]),
                        change_method=str(tracking_cfg["change_method"]),
                        baseline_run_id=tracking_cfg.get("baseline_run_id"),
                        experiment_status="failed",
                    )
                    params = eval_tracking.build_evaluation_params(
                        record,
                        conf_fixed=conf_fixed,
                        iou_match=iou_match,
                        conf_sweep_spec=conf_sweep_spec,
                        iou_sweep_spec=iou_sweep_spec,
                        metadata_build_hash=metadata_build_hash,
                    )
                    mlflow_id = eval_tracking.log_evaluation_run(
                        tracking_uri=str(tracking_cfg["uri"]),
                        experiment_name=str(tracking_cfg["experiment"]),
                        run_dir=run_dir,
                        record=record,
                        metrics=metrics_out,
                        latency=latency_data,
                        description=description,
                        tags=tags,
                        params=params,
                        log_artifacts=False,
                        failed=True,
                    )
                    record["mlflow_run_id"] = mlflow_id
                    rundir.write_record(run_dir, record)
                except Exception:
                    logger.exception("실패 평가 Run의 MLflow 기록에 실패했습니다.")
            raise
        finally:
            runlog.detach(handler)


@hydra.main(version_base=None, config_path=EVAL_CONFIG_PATH, config_name="evaluate")
def main(cfg):
    config = OmegaConf.to_container(cfg, resolve=True)
    setup_logging(config["log_level"], config["log_levels"])
    interrupt_on_sigterm()
    run_evaluation_job(config, Path.cwd())


if __name__ == "__main__":
    main()
