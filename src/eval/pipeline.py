"""추론과 정량·정성 평가의 실행 순서를 제어한다."""

import logging
import math
from collections.abc import Callable
from pathlib import Path

from data.metadata import verify_metadata_inputs
from data.validate import resolve_image_root
from eval import metrics as eval_metrics
from eval import qualitative as eval_qual
from eval import slices as eval_slices
from eval.inputs import EvaluationInputs, load_evaluation_inputs, load_test_subsets
from eval.registry import get_model_spec, prediction_model_fields
from tracking import common, provenance, rundir, session
from tracking import eval as eval_tracking
from tracking.eval import record_mlflow
from tracking.schema import format_eval_run_name, format_infer_run_name
from utils.file_io import read_json, write_json, write_yaml

logger = logging.getLogger(__name__)

SHARED_INFERENCE_KEYS = (
    "log_level",
    "log_levels",
    "registry",
    "model_id",
    "dataset",
    "dataset_dir",
    "split",
    "output_root",
    "device",
    "inference",
    "latency",
)


def _short_hash(path: Path) -> str:
    return (provenance.file_sha256(path) or "")[:12]


def _prediction_options(inference: dict) -> dict:
    """추론, 지연 측정, 평가 조건에 같은 값을 적용한다."""
    return {
        "imgsz": int(inference["imgsz"]),
        "conf": float(inference["conf"]),
        "iou": float(inference["iou"]),
        "max_det": int(inference["max_det"]),
    }


def run_inference_job(
    config: dict,
    repo_dir: Path,
    *,
    load_detector: Callable[..., object],
    run_dataset: Callable[..., dict],
    measure_latency_fn: Callable[..., dict],
    prefix: str | None = None,
) -> Path:
    """모델 레지스트리에서 모델을 불러 분할 전체 추론과 지연 측정을 실행한다."""
    spec = get_model_spec(Path(config["registry"]), str(config["model_id"]))
    dataset_dir = Path(config["dataset_dir"])
    split = str(config["split"])
    annotation_file = dataset_dir / "annotations" / f"{split}.json"
    if not annotation_file.is_file():
        raise FileNotFoundError(f"분할 COCO JSON이 없습니다: {annotation_file}")
    image_root = resolve_image_root(dataset_dir)

    run_prefix = prefix or str(config.get("run_prefix") or "run")
    run_kind = str(config.get("run_kind") or ("eval" if run_prefix == "ev" else "infer"))
    limit = config["inference"].get("limit")
    if (
        run_kind == "eval"
        and limit is not None
        and limit > 0
        and int(limit) < len(read_json(annotation_file)["images"])
    ):
        raise ValueError("전체 평가에 부분 추론을 사용할 수 없습니다. inference.limit을 확인하세요.")
    change_method = str(config.get("change_method") or "eval")

    def build_name(seq: str) -> str:
        if run_kind == "eval":
            return format_eval_run_name(seq, split, spec.model_id, spec.role, change_method)
        return format_infer_run_name(seq, split, spec.model_id)

    run_dir = rundir.claim(
        Path(config["output_root"]),
        config.get("name"),
        prefix=run_prefix,
        name_builder=build_name,
    )
    with rundir.lock(run_dir), session.execution_log(run_dir):
        record: dict | None = None
        try:
            write_yaml(run_dir / "config.yaml", config)
            prov = provenance.collect(dataset_dir, repo_dir)
            inf_cfg = config["inference"]
            predict_options = _prediction_options(inf_cfg)
            record = session.new_prediction_record(
                run_dir,
                repo_dir,
                model_fields=prediction_model_fields(spec),
                prov=prov,
                split=split,
                annotation_file=annotation_file,
                inference={
                    **predict_options,
                    "batch": int(inf_cfg["batch"]),
                    "device": str(config["device"]),
                },
            )
            rundir.write_record(run_dir, record)

            logger.info("모델 적재: %s (%s)", spec.model_id, spec.weights)
            detector = load_detector(spec, device=str(config["device"]))
            record["inference"]["device"] = detector.device

            vis_cfg = config.get("visualize") or {}
            vis_count = int(vis_cfg.get("count", 0))
            vis_dir = (run_dir / "visualizations") if vis_count > 0 else None

            pred_path = run_dir / "predictions.jsonl"
            summary = run_dataset(
                detector,
                annotation_file,
                image_root,
                pred_path,
                **predict_options,
                batch_size=int(inf_cfg["batch"]),
                limit=limit,
                visualize_dir=vis_dir,
                visualize_count=vis_count,
                visualize_conf=float(vis_cfg.get("conf", 0.25)),
            )
            record["predictions_sha256"] = _short_hash(pred_path)
            record["inference_summary"] = summary

            lat_cfg = config.get("latency") or {}
            if lat_cfg.get("enabled", True):
                lat_split = str(lat_cfg.get("annotation_split", "val"))
                lat_ann = dataset_dir / "annotations" / f"{lat_split}.json"
                if not lat_ann.is_file():
                    lat_ann = annotation_file
                lat_result = measure_latency_fn(
                    detector,
                    lat_ann,
                    image_root,
                    warmup=int(lat_cfg.get("warmup", 20)),
                    num_images=int(lat_cfg.get("images", 200)),
                    **predict_options,
                )
                write_json(run_dir / "latency.json", lat_result)
                logger.info(
                    "지연 측정 완료: mean=%.2f ms, p50=%.2f ms, p95=%.2f ms",
                    lat_result["mean_ms"],
                    lat_result["p50_ms"],
                    lat_result["p95_ms"],
                )

            session.finish_run(run_dir, record, status="predicted")
            logger.info("추론 완료: %s (%d장)", run_dir, summary["images"])
            return run_dir
        except (Exception, KeyboardInterrupt) as error:
            logger.exception("추론 실패: %s", run_dir)
            if record is not None:
                session.finish_run(run_dir, record, error=error)
            raise


def parse_sweep(eval_cfg: dict, prefix: str) -> tuple[list[float], str]:
    """설정에서 스윕 격자(list[float])와 기록용 범위 문자열을 만든다."""
    start = float(eval_cfg[f"{prefix}_sweep_start"])
    end = float(eval_cfg[f"{prefix}_sweep_end"])
    step = float(eval_cfg[f"{prefix}_sweep_step"])
    if not 0 <= start <= end <= 1:
        raise ValueError(f"{prefix} 스윕 범위는 0 이상 1 이하의 오름차순이어야 합니다.")
    if not math.isfinite(step) or step <= 0:
        raise ValueError(f"{prefix} 스윕 간격은 유한한 양수여야 합니다.")
    values: list[float] = []
    cur = start
    while cur <= end + 1e-9:
        values.append(round(cur, 4))
        if cur >= end:
            break
        next_value = cur + step
        if next_value == cur:
            raise ValueError(f"{prefix} 스윕 간격이 너무 작습니다.")
        cur = next_value
    spec = (
        f"{eval_cfg[f'{prefix}_sweep_start']}:"
        f"{eval_cfg[f'{prefix}_sweep_end']}:"
        f"{eval_cfg[f'{prefix}_sweep_step']}"
    )
    return values, spec


def _evaluation_directory(
    config: dict,
    repo_dir: Path,
    run_inference: Callable[[dict, Path], Path] | None,
) -> Path:
    """기존 예측 폴더를 확인한다. 폴더를 지정하지 않으면 먼저 추론한다."""
    if config.get("run_dir"):
        run_dir = Path(config["run_dir"])
        if not run_dir.is_dir():
            raise FileNotFoundError(f"평가 실행 폴더가 없습니다: {run_dir}")
        return run_dir
    if run_inference is None:
        raise ValueError("run_dir이 없으면 run_inference 함수를 넘겨야 합니다.")
    inference = {key: config[key] for key in SHARED_INFERENCE_KEYS}
    inference.update(
        name=config.get("name"),
        run_kind="eval",
        change_method=str(config["tracking"].get("change_method") or "eval"),
        visualize={"count": 0, "conf": 0.25},
    )
    return run_inference(inference, repo_dir)


def _evaluate_details(
    inputs: EvaluationInputs,
    eval_cfg: dict,
    per_image_rows: list[dict],
    match_records: list[dict],
    metadata_dir: Path | None,
) -> None:
    """검증을 마친 메타데이터를 슬라이스 평가와 사례 선별에 함께 쓴다."""
    metadata_by_file = None
    if metadata_dir is not None:
        metadata_by_file = eval_slices.load_split_metadata(metadata_dir, inputs.split)
        logger.info("Slice 평가 시작: %s (metadata=%d행)", inputs.run_dir, len(metadata_by_file))
        eval_slices.evaluate_slices(
            inputs.coco,
            inputs.predictions,
            per_image_rows,
            metadata_by_file,
            low_sample_threshold=int(eval_cfg.get("low_sample_threshold", 50)),
            output_csv=inputs.run_dir / "slices.csv",
        )

    cases_per_type = int(eval_cfg.get("qualitative_cases_per_type", 20))
    if cases_per_type > 0:
        image_root = resolve_image_root(inputs.dataset_dir)
        logger.info("정성 사례 선별 시작: 유형별 최대 %d장", cases_per_type)
        eval_qual.select_and_render_cases(
            inputs.coco,
            inputs.predictions,
            per_image_rows,
            match_records,
            image_root,
            inputs.run_dir / "qualitative",
            model_id=inputs.model_id,
            cases_per_type=cases_per_type,
            seed=int(eval_cfg.get("qualitative_seed", 0)),
            metadata_by_file=metadata_by_file,
            filter_key=eval_cfg.get("qualitative_filter_key"),
            filter_value=eval_cfg.get("qualitative_filter_value"),
        )


def _log_evaluation_summary(run_dir: Path, metrics_out: dict) -> None:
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


def run_evaluation_job(
    config: dict,
    repo_dir: Path,
    *,
    run_inference: Callable[[dict, Path], Path] | None = None,
) -> Path:
    """추론(선택) → 정량·Slice·정성 평가 → MLflow 기록을 실행한다."""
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

    eval_cfg = config["eval"]
    conf_fixed = float(eval_cfg["conf_fixed"])
    iou_match = float(eval_cfg["iou_match"])
    conf_grid, conf_sweep_spec = parse_sweep(eval_cfg, "conf")
    iou_grid, iou_sweep_spec = parse_sweep(eval_cfg, "iou")

    run_dir = _evaluation_directory(config, repo_dir, run_inference)
    dataset_dir = Path(config["dataset_dir"])
    with rundir.lock(run_dir):
        record = rundir.read_record(run_dir)
        metadata_build_hash = None
        metrics_out = None
        latency_data = None
        diff_tags_map = None

        def log_result(*, failed: bool) -> None:
            record_mlflow(
                tracking_cfg,
                run_dir=run_dir,
                record=record,
                metrics_out=metrics_out,
                latency_data=latency_data,
                description=description,
                conf_fixed=conf_fixed,
                iou_match=iou_match,
                conf_sweep_spec=conf_sweep_spec,
                iou_sweep_spec=iou_sweep_spec,
                metadata_build_hash=metadata_build_hash,
                failed=failed,
                dataset_dir=dataset_dir,
                diff_tags_map=diff_tags_map,
            )

        with session.execution_log(run_dir):
            try:
                session.start_evaluation(run_dir, record, config)
                inputs = load_evaluation_inputs(run_dir, repo_dir, dataset_dir, record)
                latency_path = run_dir / "latency.json"
                if latency_path.is_file():
                    latency_data = read_json(latency_path)
                write_yaml(run_dir / "config.yaml", config)
                if tracking_kind == "mlflow":
                    diff_tags_map = common.record_config_diff(
                        config, repo_dir, run_dir, tracking_uri=str(tracking_cfg["uri"])
                    )

                conditions = {
                    "dataset": record["dataset"],
                    "dataset_hash": record["dataset_hash"],
                    "split": inputs.split,
                    "split_hash": record["split_hash"],
                    **_prediction_options(record["inference"]),
                }
                override_best = eval_cfg.get("override_best_conf")
                if inputs.split == "test" and override_best is None:
                    logger.warning("test 평가에 override_best_conf가 지정되지 않았습니다.")

                logger.info("정량 평가 시작: %s (%s, %s)", run_dir, inputs.model_id, inputs.split)
                metrics_out, per_image_rows, match_records = eval_metrics.evaluate_predictions(
                    inputs.coco,
                    inputs.predictions,
                    run_dir,
                    conditions=conditions,
                    model_id=inputs.model_id,
                    conf_fixed=conf_fixed,
                    iou_match=iou_match,
                    conf_grid=conf_grid,
                    iou_grid=iou_grid,
                    override_best_conf=float(override_best) if override_best is not None else None,
                    subset_docs=load_test_subsets(dataset_dir, inputs.split),
                )
                record["matches_sha256"] = _short_hash(run_dir / "matches.jsonl")
                record["per_image_sha256"] = _short_hash(run_dir / "per_image.csv")

                metadata_dir = None
                if config.get("metadata_dir"):
                    build_path = Path(config["metadata_dir"]) / "build.json"
                    if build_path.is_file():
                        metadata_dir = build_path.parent
                        build_info = verify_metadata_inputs(metadata_dir, dataset_dir)
                        metadata_build_hash = _short_hash(build_path)
                        logger.info("메타데이터 확인: raw_meta=%s", build_info.get("raw_meta"))
                _evaluate_details(inputs, eval_cfg, per_image_rows, match_records, metadata_dir)

                session.finish_run(run_dir, record)

                if tracking_kind == "mlflow":
                    log_result(failed=False)

                _log_evaluation_summary(run_dir, metrics_out)
                return run_dir
            except (Exception, KeyboardInterrupt) as error:
                logger.exception("평가 실패: %s", run_dir)
                session.finish_run(run_dir, record, error=error)
                if tracking_kind == "mlflow":
                    try:
                        log_result(failed=True)
                    except Exception:
                        logger.exception("실패 평가 Run의 MLflow 기록에 실패했습니다.")
                raise
