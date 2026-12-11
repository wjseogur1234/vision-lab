"""평가 실행 및 두 평가 Run 비교 오케스트레이션 모듈 (TASK-02, 04, 06, 07, 08)."""

import logging
import math
import uuid
from collections.abc import Callable
from pathlib import Path

from data.metadata import verify_metadata_inputs
from data.validate import resolve_image_root
from eval import baseline as eval_baseline
from eval import metrics as eval_metrics
from eval import qualitative as eval_qual
from eval import slices as eval_slices
from eval import tracking as eval_tracking
from infer.schema import ModelSpec, read_predictions_jsonl
from train import provenance, rundir
from train import tracking as train_tracking
from utils.config_diff import compute_config_diff, diff_tags, write_config_diff
from utils.file_io import read_csv, read_json, read_jsonl, write_json, write_yaml
from utils.logger import attach_file_handler, detach_handler
from utils.tracking_schema import format_eval_run_name, format_infer_run_name

logger = logging.getLogger(__name__)

# LibreYOLO 로그는 execution.log에 쓰지 않는다. 학습 실행 폴더와 같은 규칙이다.
EXCLUDED_LOGGERS = ("libreyolo",)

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


def _mark_run_failed(run_dir: Path, record: dict, error: BaseException) -> None:
    record["status"] = "failed"
    record["finished"] = rundir.utc_now()
    record["error"] = f"{type(error).__name__}: {error}"
    rundir.write_record(run_dir, record)


def _build_prediction_record(
    *,
    run_dir: Path,
    repo_dir: Path,
    spec: ModelSpec,
    prov: dict,
    split: str,
    annotation_file: Path,
    inf_cfg: dict,
    device: str,
) -> dict:
    logged_model_id = spec.logged_model_id or eval_baseline.read_train_logged_model_id(
        spec.train_run_dir
    )
    return {
        "schema_version": 1,
        "id": str(uuid.uuid4()),
        "name": run_dir.name,
        "mlflow_run_name": None,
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
        "train_mlflow_run_id": eval_baseline.read_train_mlflow_run_id(spec.train_run_dir),
        "logged_model_id": logged_model_id,
        "registry_version": spec.registry_version,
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
            "device": device,
        },
        "git_commit": prov["git_commit"],
        "git_branch": prov["git_branch"],
        "git_dirty": prov["git_dirty"],
        "libreyolo_version": provenance.libreyolo_version(),
        "mlflow_run_id": None,
        "predictions_sha256": None,
        "matches_sha256": None,
        "per_image_sha256": None,
        "created": rundir.utc_now(),
        "finished": None,
        "error": None,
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
    spec = eval_baseline.get_model_spec(Path(config["registry"]), str(config["model_id"]))
    dataset_dir = Path(config["dataset_dir"])
    split = str(config["split"])
    annotation_file = dataset_dir / "annotations" / f"{split}.json"
    if not annotation_file.is_file():
        raise FileNotFoundError(f"분할 COCO JSON이 없습니다: {annotation_file}")
    image_root = resolve_image_root(dataset_dir)

    run_prefix = prefix or str(config.get("run_prefix") or "run")
    run_kind = str(config.get("run_kind") or ("eval" if run_prefix == "ev" else "infer"))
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
    with rundir.lock(run_dir):
        handler = attach_file_handler(run_dir / "execution.log", exclude=EXCLUDED_LOGGERS)
        record: dict | None = None
        try:
            write_yaml(run_dir / "config.yaml", config)
            prov = provenance.collect(dataset_dir, repo_dir)
            inf_cfg = config["inference"]
            record = _build_prediction_record(
                run_dir=run_dir,
                repo_dir=repo_dir,
                spec=spec,
                prov=prov,
                split=split,
                annotation_file=annotation_file,
                inf_cfg=inf_cfg,
                device=str(config["device"]),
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
            record["predictions_sha256"] = (provenance.file_sha256(pred_path) or "")[:12]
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
                    conf=float(inf_cfg["conf"]),
                    iou=float(inf_cfg["iou"]),
                    imgsz=int(inf_cfg["imgsz"]),
                    max_det=int(inf_cfg["max_det"]),
                )
                write_json(run_dir / "latency.json", lat_result)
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
            if record is not None:
                _mark_run_failed(run_dir, record, error)
            raise
        finally:
            detach_handler(handler)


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


def load_test_subsets(dataset_dir: Path, split: str) -> dict[str, dict] | None:
    """test 분할이면 test-*.json 출처별 COCO 문서를 읽는다."""
    if split != "test":
        return None
    ann_dir = Path(dataset_dir) / "annotations"
    subsets = {path.stem: read_json(path) for path in sorted(ann_dir.glob("test-*.json"))}
    return subsets or None


def record_mlflow(
    tracking_cfg: dict,
    *,
    run_dir: Path,
    record: dict,
    metrics_out: dict | None,
    latency_data: dict | None,
    description: str,
    conf_fixed: float,
    iou_match: float,
    conf_sweep_spec: str,
    iou_sweep_spec: str,
    metadata_build_hash: str | None,
    failed: bool,
    dataset_dir: Path | None = None,
    diff_tags_map: dict[str, str] | None = None,
) -> str:
    """평가 Run의 MLflow tag·param·지표·아티팩트를 기록하고 run.json을 갱신한다."""
    tags = eval_tracking.build_evaluation_tags(
        record,
        experiment_objective=str(tracking_cfg["experiment_objective"]),
        change_target=str(tracking_cfg["change_target"]),
        change_method=str(tracking_cfg["change_method"]),
        baseline_run_id=tracking_cfg.get("baseline_run_id"),
        experiment_status="failed" if failed else "valid",
        change_scope=str(tracking_cfg.get("change_scope") or "single"),
        secondary_targets=tracking_cfg.get("change_secondary_targets"),
        current_best_run_id=tracking_cfg.get("current_best_run_id"),
        diff_tags_map=diff_tags_map,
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
        log_artifacts=False if failed else bool(tracking_cfg.get("log_artifacts", True)),
        failed=failed,
        dataset_dir=dataset_dir,
        register_model=bool(tracking_cfg.get("register_model", False)),
    )
    record["mlflow_run_id"] = mlflow_run_id
    rundir.write_record(run_dir, record)
    return mlflow_run_id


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

    if config.get("run_dir"):
        run_dir = Path(config["run_dir"])
        if not run_dir.is_dir():
            raise FileNotFoundError(f"평가 실행 폴더가 없습니다: {run_dir}")
    else:
        if run_inference is None:
            raise ValueError("run_dir이 없으면 run_inference 함수를 넘겨야 합니다.")
        inf_config = {k: config[k] for k in SHARED_INFERENCE_KEYS}
        inf_config["name"] = config.get("name")
        inf_config["run_kind"] = "eval"
        inf_config["change_method"] = str(tracking_cfg.get("change_method") or "eval")
        inf_config["visualize"] = {"count": 0, "conf": 0.25}
        run_dir = run_inference(inf_config, repo_dir)

    with rundir.lock(run_dir):
        record = rundir.read_record(run_dir)
        handler = attach_file_handler(run_dir / "execution.log", exclude=EXCLUDED_LOGGERS)
        metadata_build_hash = None
        metrics_out = None
        latency_data = None
        dataset_dir = Path(config["dataset_dir"])
        diff_tags_map = None
        try:
            record["status"] = "evaluating"
            if config.get("name") is None:
                if "__" in run_dir.name:
                    record["mlflow_run_name"] = run_dir.name
                else:
                    record["mlflow_run_name"] = format_eval_run_name(
                        run_dir.name,
                        str(record["split"]),
                        str(record["model_id"]),
                        str(record.get("role") or "candidate"),
                        str(tracking_cfg.get("change_method") or "eval"),
                    )
            rundir.write_record(run_dir, record)
            split = str(record["split"])
            annotation_path = repo_dir / record["annotation_file"]
            if not annotation_path.is_file():
                annotation_path = dataset_dir / "annotations" / f"{split}.json"
            coco_doc = read_json(annotation_path)

            pred_path = run_dir / "predictions.jsonl"
            if not pred_path.is_file():
                raise FileNotFoundError(f"predictions.jsonl이 없습니다: {pred_path}")
            predictions = read_predictions_jsonl(pred_path)

            latency_path = run_dir / "latency.json"
            if latency_path.is_file():
                latency_data = read_json(latency_path)

            write_yaml(run_dir / "config.yaml", config)
            if tracking_kind == "mlflow":
                baseline_run_id = tracking_cfg.get("baseline_run_id")
                base_cfg, base_name = train_tracking.load_baseline_config(
                    str(tracking_cfg["uri"]), baseline_run_id, repo_dir
                )
                diff_doc = compute_config_diff(
                    base_cfg,
                    config,
                    baseline_run_id=None
                    if str(baseline_run_id or "") in {"", "none"}
                    else str(baseline_run_id),
                    baseline_run_name=base_name,
                )
                write_config_diff(run_dir / "config_diff.json", diff_doc)
                diff_tags_map = diff_tags(diff_doc)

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
                subset_docs=load_test_subsets(dataset_dir, split),
            )
            record["matches_sha256"] = (provenance.file_sha256(run_dir / "matches.jsonl") or "")[:12]
            record["per_image_sha256"] = (
                provenance.file_sha256(run_dir / "per_image.csv") or ""
            )[:12]

            metadata_by_file = None
            meta_dir_cfg = config.get("metadata_dir")
            if meta_dir_cfg:
                metadata_dir = Path(meta_dir_cfg)
                build_path = metadata_dir / "build.json"
                if build_path.is_file():
                    build_info = verify_metadata_inputs(metadata_dir, dataset_dir)
                    metadata_build_hash = (provenance.file_sha256(build_path) or "")[:12]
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

            cases_per_type = int(eval_cfg.get("qualitative_cases_per_type", 20))
            if cases_per_type > 0:
                image_root = resolve_image_root(dataset_dir)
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
                    failed=False,
                    dataset_dir=dataset_dir,
                    diff_tags_map=diff_tags_map,
                )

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
            _mark_run_failed(run_dir, record, error)
            if tracking_kind == "mlflow":
                try:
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
                        failed=True,
                        dataset_dir=dataset_dir,
                        diff_tags_map=diff_tags_map,
                    )
                except Exception:
                    logger.exception("실패 평가 Run의 MLflow 기록에 실패했습니다.")
            raise
        finally:
            detach_handler(handler)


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


def load_run_artifacts(run_dir: Path) -> tuple[list, list[dict], list[dict]]:
    """나란히 비교에 필요한 predictions·per_image·matches를 읽는다."""
    return (
        read_predictions_jsonl(run_dir / "predictions.jsonl"),
        read_csv(run_dir / "per_image.csv"),
        read_jsonl(run_dir / "matches.jsonl"),
    )


def compare_runs(
    run_a_dir: Path,
    run_b_dir: Path,
    *,
    dataset_dir: Path,
    output_root: Path = Path("outputs/runs/detect/eval/compare"),
    max_improved: int = 10,
    max_degraded: int = 10,
) -> Path:
    """두 평가 Run의 정량·slice·나란히 비교 결과를 생성한다."""
    run_a_dir = Path(run_a_dir)
    run_b_dir = Path(run_b_dir)
    info_a, metrics_a, lat_a = load_completed_run(run_a_dir)
    info_b, metrics_b, lat_b = load_completed_run(run_b_dir)

    comparison = eval_baseline.compare_metrics(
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
            preds_a, per_a, matches_a = load_run_artifacts(run_a_dir)
            preds_b, per_b, matches_b = load_run_artifacts(run_b_dir)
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
