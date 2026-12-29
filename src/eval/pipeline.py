"""정량·슬라이스·정성 평가와 MLflow 기록의 실행 순서를 제어한다.

예측이 없으면 호출자가 넘긴 추론 함수로 먼저 예측을 만든다.
"""

import logging
import math
import shutil
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

from data.execution import evaluation_input
from data.metadata import verify_metadata_inputs
from eval import metrics as eval_metrics
from eval import qualitative as eval_qual
from eval import slices as eval_slices
from eval.inputs import EvaluationInputs, load_evaluation_inputs, load_test_subsets
from infer.schema import prediction_options
from tracking import common, layout, mlflow_views, provenance, rundir, session
from tracking import eval as eval_tracking
from tracking.eval import record_mlflow
from utils.dataset_paths import recorded_path
from utils.file_io import read_json, sha256_file, write_yaml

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
    """재사용하는 원본의 예측과 설정은 수정하지 않는다."""
    if config.get("run_dir"):
        from tracking.run_catalog import resolve

        source = resolve(config["run_dir"])
        if not source.is_dir():
            raise FileNotFoundError(f"평가 실행 폴더가 없습니다: {source}")
        previous = rundir.read_record(source)
        if previous.get("kind", "infer") not in ("infer", "eval") or previous.get("status") not in (
            "completed", "predicted"
        ):
            raise ValueError("추론 또는 평가를 완료한 실행만 재사용할 수 있습니다.")
        split = previous["split"]
        options = config["eval"]
        override = options.get("override_best_conf")
        eval_metrics.validate_best_conf(split, float(override) if override is not None else None)
        expected = Path(config["dataset_dir"]) / "annotations" / f"{split}.json"
        stored = recorded_path(previous["annotation_file"], repo_dir)
        if stored.resolve() != expected.resolve():
            raise ValueError(f"추론과 평가 데이터셋이 다릅니다: {stored} / {expected}")
        if previous.get("annotation_sha256") != provenance.short_sha256(expected):
            raise ValueError(f"추론 후 정답 파일이 바뀌었습니다: {expected}")
        inputs = evaluation_input(
            expected.parent.parent, repo_dir, split, previous.get("class_map", {}),
        )
        if inputs:
            entry = inputs["evaluation"]
            saved = previous.get("dataset_inputs", {}).get("evaluation")
            if saved and any(saved.get(k) != entry[k] for k in ("uid", "input_digest")):
                raise ValueError("기존 추론과 평가 입력이 다릅니다.")
            if previous.get("inference_summary", {}).get("images") != entry["images"]:
                raise ValueError("부분 추론을 전체 평가에 사용할 수 없습니다.")
            if not saved:
                from tracking.run_inputs import checked_inputs, load_inputs

                rows = checked_inputs(
                    layout.metadata(source) / "run.json", previous, load_inputs(repo_dir)
                )
                if not rows or any(r["uid"] != entry["uid"] for r in rows):
                    raise ValueError("기존 예측과 릴리스의 연결이 검증되지 않았습니다.")
        original = layout.evaluation(source) / "predictions.json"
        if not original.is_file():
            original = original.with_suffix(".jsonl")
        digest = previous.get("predictions_sha256")
        if not digest or sha256_file(original, len(digest)) != digest:
            raise ValueError(f"예측 파일 해시 불일치: {original}")
        # 재사용한 예측의 원래 실행명과 분리하고, 새 평가와 같은 규칙을 적용한다.
        current = provenance.collect(Path(config["dataset_dir"]), repo_dir)
        name = current["dataset"] if inputs else previous["dataset"]
        experiment = layout.experiment_name(config, "eval", dataset=name)
        run, fields = layout.allocate(Path(config["output_root"]), experiment, "eval")
        record = {key: previous[key] for key in (
            "model", "model_id", "role", "weights", "weights_sha256", "class_map", "train_run_dir",
            "train_mlflow_run_id", "logged_model_id", "registry_version", "initial_baseline",
            "source_model", "annotation_file", "annotation_sha256", "dataset", "dataset_source",
            "dataset_hash", "split", "split_hash", "inference", "inference_summary", "predictions_sha256",
        ) if key in previous}
        record["annotation_file"] = rundir.relative_path(expected, repo_dir)
        if inputs:
            record["dataset_inputs"] = inputs
            record["dataset"] = name
            record["dataset_hash"] = current["dataset_hash"]
            record["split_hash"] = current["split_hash"]
        for key in ("git_commit", "git_dirty", "git_branch"):
            record[key] = current[key]
        record.update(fields, task="detect", splits=[split], source_prediction_run_id=previous["id"],
                      run_dir=rundir.relative_path(run, repo_dir), mlflow_run_id=None,
                      libreyolo_version=provenance.libreyolo_version(), torch_version=provenance.torch_version())
        if inputs or not previous.get("dataset_info"):
            record["dataset_info"] = provenance.dataset_info(Path(config["dataset_dir"]), repo_dir, current)
        else:
            record["dataset_info"] = previous["dataset_info"]
        try:
            rundir.write_record(run, record)
            shutil.copy2(original, run / original.name)
            latency = source / "profiling/latency.json"
            if latency.exists():
                (run / "profiling").mkdir()
                shutil.copy2(latency, run / "profiling/latency.json")
        except (Exception, KeyboardInterrupt) as error:
            session.finish_run(run, record, error=error)
            raise
        return run
    if run_inference is None:
        raise ValueError("run_dir이 없으면 run_inference 함수를 넘겨야 합니다.")
    inference = {key: config[key] for key in SHARED_INFERENCE_KEYS}
    for key in ("dataset_scope", "dataset_uid", "release_key"):
        if key in config:
            inference[key] = config[key]
    inference.update(
        experiment_name=config.get("experiment_name"),
        run_kind="eval", naming=config.get("naming"), overrides=config.get("overrides", []),
        # 추론 도중 실패해도 같은 eval 실행에 종료 상태와 로그를 연결한다.
        tracking=config["tracking"],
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
            output_csv=layout.evaluation(inputs.run_dir) / "slices.csv",
        )

    cases_per_type = int(eval_cfg.get("qualitative_cases_per_type", 20))
    if cases_per_type > 0:
        logger.info("정성 사례 선별 시작: 유형별 최대 %d장", cases_per_type)
        eval_qual.write_cases(
            per_image_rows,
            match_records,
            layout.evaluation(inputs.run_dir) / "qualitative",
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


def _tracking_description(tracking_cfg: dict) -> str:
    """MLflow에 기록할 때만 Description을 만들고 형식을 검사한다."""
    if str(tracking_cfg["kind"]) != "mlflow":
        return ""
    desc_cfg = tracking_cfg["description"]
    description = eval_tracking.build_description(
        objective=str(desc_cfg.get("objective") or ""),
        hypothesis=str(desc_cfg.get("hypothesis") or ""),
        changes=str(desc_cfg.get("changes") or ""),
        baseline_ref=str(desc_cfg.get("baseline_ref") or ""),
    )
    eval_tracking.validate_description(description)
    return description


def _evaluation_conditions(record: dict, split: str) -> dict:
    """두 평가를 비교할 때 같아야 하는 데이터와 추론 조건이다."""
    return {
        "dataset": record["dataset"],
        "dataset_hash": record["dataset_hash"],
        "split": split,
        "split_hash": record["split_hash"],
        **prediction_options(record["inference"]),
    }


def _verified_metadata_dir(config: dict, dataset_dir: Path) -> tuple[Path | None, str | None]:
    """build.json이 있는 메타데이터 폴더의 입력 해시를 검사한다. 없으면 건너뛴다."""
    if not config.get("metadata_dir"):
        return None, None
    build_path = Path(config["metadata_dir"]) / "build.json"
    if not build_path.is_file():
        return None, None
    metadata_dir = build_path.parent
    build_info = verify_metadata_inputs(metadata_dir, dataset_dir)
    build_hash = provenance.short_sha256(build_path)
    logger.info("메타데이터 확인: raw_meta=%s", build_info.get("raw_meta"))
    return metadata_dir, build_hash


def run_evaluation_job(
    config: dict,
    repo_dir: Path,
    *,
    run_inference: Callable[[dict, Path], Path] | None = None,
) -> Path:
    """추론(선택) → 정량·Slice·정성 평가 → MLflow 기록을 실행한다."""
    tracking_cfg = config["tracking"]
    tracking_kind = str(tracking_cfg["kind"])
    description = _tracking_description(tracking_cfg)

    eval_cfg = config["eval"]
    conf_fixed = float(eval_cfg["conf_fixed"])
    iou_match = float(eval_cfg["iou_match"])
    conf_grid, conf_sweep_spec = parse_sweep(eval_cfg, "conf")
    iou_grid, iou_sweep_spec = parse_sweep(eval_cfg, "iou")

    override_best = eval_cfg.get("override_best_conf")
    if isinstance(override_best, str):
        try:
            override_best = float(override_best)
        except ValueError as error:
            raise ValueError("eval.override_best_conf에 숫자를 지정하세요.") from error
    if not config.get("run_dir"):
        eval_metrics.validate_best_conf(config["split"], override_best)
    variant = (config.get("naming") or {}).get("variant")
    variant = layout.token(variant) if variant else None
    run_dir = _evaluation_directory(config, repo_dir, run_inference)
    dataset_dir = Path(config["dataset_dir"])
    with rundir.lock(run_dir):
        record = rundir.read_record(run_dir)
        if tracking_kind == "mlflow" and record.get("experiment_name"):
            tracking_cfg = {**tracking_cfg, "experiment": record["experiment_name"]}
            config = {**config, "tracking": tracking_cfg}
        eval_metrics.validate_best_conf(record["split"], override_best)
        if record.get("schema_version") == 2:
            if variant:
                record["variant"] = variant
            record["protocol"] = {
                "evaluator": "person-detection-v1",
                "implementation_sha256": sha256_file(Path(eval_metrics.__file__)),
                "faster_coco_eval": version("faster-coco-eval"),
                "conf_fixed": conf_fixed,
                "iou_match": iou_match,
                "conf_sweep": conf_sweep_spec, "iou_sweep": iou_sweep_spec,
                "override_best_conf": override_best,
            }
            record["fiftyone"] = {
                "dataset_name": record["dataset"],
                "prediction_field": "pred_" + record["run_id"][:8],
                "evaluation_key": "eval_" + record["run_id"][:8],
            }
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

        result = layout.evaluation(run_dir)
        with (
            mlflow_views.on_finish(run_dir, tracking_cfg),
            session.execution_log(run_dir, phase="eval"),
        ):
            try:
                session.start_evaluation(run_dir, record)
                inputs = load_evaluation_inputs(run_dir, repo_dir, dataset_dir, record)
                latency_path = run_dir / "profiling/latency.json"
                if not latency_path.is_file():
                    latency_path = result / "latency.json"
                if latency_path.is_file():
                    latency_data = read_json(latency_path)
                snapshot = layout.configuration(run_dir)
                write_yaml(snapshot / "config.yaml", config)
                if snapshot != run_dir:
                    write_yaml(snapshot / "overrides.yaml", config.get("overrides", []))
                if tracking_kind == "mlflow":
                    diff_tags_map = common.record_config_diff(
                        config, repo_dir, run_dir, tracking_uri=str(tracking_cfg["uri"])
                    )

                logger.info("정량 평가 시작: %s (%s, %s)", run_dir, inputs.model_id, inputs.split)
                metrics_out, per_image_rows, match_records = eval_metrics.evaluate_predictions(
                    inputs.coco,
                    inputs.predictions,
                    result,
                    conditions=_evaluation_conditions(record, inputs.split),
                    model_id=inputs.model_id,
                    conf_fixed=conf_fixed,
                    iou_match=iou_match,
                    conf_grid=conf_grid,
                    iou_grid=iou_grid,
                    override_best_conf=override_best,
                    subset_docs=load_test_subsets(dataset_dir, inputs.split),
                )
                record["metrics_sha256"] = sha256_file(result / "metrics.json")
                record["matches_sha256"] = provenance.short_sha256(result / "matches.jsonl")
                record["per_image_sha256"] = provenance.short_sha256(result / "per_image.csv")

                metadata_dir, metadata_build_hash = _verified_metadata_dir(config, dataset_dir)
                _evaluate_details(inputs, eval_cfg, per_image_rows, match_records, metadata_dir)
                if (result / "slices.csv").is_file():
                    record["slices_sha256"] = sha256_file(result / "slices.csv")
                    record["metadata_build_hash"] = metadata_build_hash

                session.finish_run(run_dir, record)

                if tracking_kind == "mlflow":
                    log_result(failed=False)

                _log_evaluation_summary(run_dir, metrics_out)
                return run_dir
            except (Exception, KeyboardInterrupt) as error:
                logger.exception("평가 실패: %s", run_dir)
                session.finish_run(run_dir, record, error=error)
                if tracking_kind == "mlflow" and not record.get("mlflow_run_id"):
                    try:
                        log_result(failed=True)
                    except Exception:
                        logger.exception("실패 평가 Run의 MLflow 기록에 실패했습니다.")
                raise
