"""독립 추론과 평가에서 같은 추론 구현을 사용한다."""

import logging
from pathlib import Path

from data.dataset_input import read_dataset_metadata, resolve_image_root
from data.execution import bind_config, evaluation_input
from eval import pipeline
from eval.registry import get_model_spec, model_source, prediction_model_fields
from infer.schema import ModelSpec, prediction_options
from tracking import layout, mlflow_views, provenance, rundir, session
from tracking.eval import inference_run
from utils.file_io import read_json, write_json, write_yaml

logger = logging.getLogger(__name__)


def _check_full_split(annotation_file: Path, limit: int | None) -> None:
    """평가에는 분할의 모든 이미지가 필요하다."""
    if (
        limit is not None
        and limit > 0
        and int(limit) < len(read_json(annotation_file)["images"])
    ):
        raise ValueError("전체 평가에 부분 추론을 사용할 수 없습니다. inference.limit을 확인하세요.")


def _new_prediction_record(
    config: dict,
    repo_dir: Path,
    run_dir: Path,
    spec: ModelSpec,
    annotation_file: Path,
    options: dict,
) -> dict:
    """데이터와 코드의 출처를 모아 추론 기록을 만든다."""
    prov = provenance.collect(Path(config["dataset_dir"]), repo_dir)
    record = session.new_prediction_record(
        run_dir,
        repo_dir,
        model_fields=prediction_model_fields(spec),
        prov=prov,
        split=str(config["split"]),
        annotation_file=annotation_file,
        inference={
            **options,
            "batch": int(config["inference"]["batch"]),
            "device": str(config["device"]),
        },
    )
    record["dataset_info"] = provenance.dataset_info(Path(config["dataset_dir"]), repo_dir, prov)
    record["source_model"] = model_source(spec)
    inputs = evaluation_input(
        Path(config["dataset_dir"]), repo_dir, record["split"], record["class_map"],
        config["inference"].get("limit"),
    )
    if inputs:
        record["dataset_inputs"] = inputs
    return record


def _latency_annotation(config: dict) -> Path | None:
    """추론을 시작하기 전에 지연 측정용 분할을 확인한다."""
    lat_cfg = config.get("latency") or {}
    if not lat_cfg.get("enabled", True):
        return None
    lat_split = str(lat_cfg.get("annotation_split", "val"))
    lat_ann = Path(config["dataset_dir"]) / "annotations" / f"{lat_split}.json"
    if not lat_ann.is_file():
        raise FileNotFoundError(f"지연 측정용 분할 파일이 없습니다: {lat_ann}")
    return lat_ann


def _record_latency(
    detector,
    lat_cfg: dict,
    lat_ann: Path,
    image_root: Path,
    options: dict,
    run_dir: Path,
) -> None:
    """설정한 분할에서 배치 1 지연 시간을 재고 latency.json에 쓴다."""
    from infer.pipeline import measure_latency

    result = measure_latency(
        detector,
        lat_ann,
        image_root,
        warmup=int(lat_cfg.get("warmup", 20)),
        num_images=int(lat_cfg.get("images", 200)),
        **options,
    )
    write_json(run_dir / "latency.json", result)
    logger.info(
        "지연 측정 완료: mean=%.2f ms, p50=%.2f ms, p95=%.2f ms",
        result["mean_ms"],
        result["p50_ms"],
        result["p95_ms"],
    )


def run_inference_job(config: dict, repo_dir: Path) -> Path:
    """모델을 불러 분할 전체를 추론하고 실행 폴더를 반환한다."""
    # 기존 예측을 평가할 때는 모델 구현을 불러오지 않는다.
    from infer.models import load
    from infer.pipeline import run_dataset_inference

    config = bind_config(config, repo_dir)
    spec = get_model_spec(Path(config["registry"]), str(config["model_id"]))
    dataset_dir = Path(config["dataset_dir"])
    split = str(config["split"])
    annotation_file = dataset_dir / "annotations" / f"{split}.json"
    if not annotation_file.is_file():
        raise FileNotFoundError(f"분할 COCO JSON이 없습니다: {annotation_file}")
    lat_ann = _latency_annotation(config)
    meta = read_dataset_metadata(dataset_dir)
    dataset = provenance.dataset_display_name(dataset_dir, repo_dir, meta)
    image_root = resolve_image_root(dataset_dir, meta)

    inf_cfg = config["inference"]
    run_kind = str(config.get("run_kind") or "infer")
    if run_kind == "eval":
        _check_full_split(annotation_file, inf_cfg.get("limit"))

    experiment = layout.experiment_name(config, run_kind, dataset=dataset)
    run_dir, fields = layout.allocate(Path(config["output_root"]), experiment, run_kind)
    result = layout.evaluation(run_dir)
    tracking = config.get("tracking") or {}
    with (
        rundir.lock(run_dir),
        mlflow_views.on_finish(run_dir, tracking),
        session.execution_log(run_dir, phase="inference"),
    ):
        record: dict | None = None
        try:
            snapshot = layout.configuration(run_dir)
            write_yaml(snapshot / "config.yaml", config)
            write_yaml(snapshot / "overrides.yaml", config.get("overrides", []))
            options = prediction_options(inf_cfg)
            record = _new_prediction_record(
                config, repo_dir, run_dir, spec, annotation_file, options
            )
            record.update(fields, task="detect", splits=[split])
            record["id"] = record["run_id"]
            record["mlflow_run_name"] = run_dir.name
            with inference_run(run_dir, record, tracking, dataset_dir=dataset_dir):
                session.write_metadata(run_dir, record)
                rundir.write_record(run_dir, record)

                logger.info("모델 적재: %s (%s)", spec.model_id, spec.weights)
                detector = load(spec, device=str(config["device"]))
                record["inference"]["device"] = detector.device

                pred_path = result / "predictions.json"
                summary = run_dataset_inference(
                    detector,
                    annotation_file,
                    image_root,
                    pred_path,
                    **options,
                    batch_size=int(inf_cfg["batch"]),
                    limit=inf_cfg.get("limit"),
                )
                record["predictions_sha256"] = provenance.short_sha256(pred_path)
                record["inference_summary"] = summary

                if lat_ann is not None:
                    _record_latency(
                        detector, config.get("latency") or {}, lat_ann, image_root,
                        options, run_dir / "profiling",
                    )

            session.finish_run(run_dir, record, status="predicted")
            logger.info("추론 완료: %s (%d장)", run_dir, summary["images"])
            return run_dir
        except (Exception, KeyboardInterrupt) as error:
            logger.exception("추론 실패: %s", run_dir)
            if record is not None:
                session.finish_run(run_dir, record, error=error)
            raise


def run_evaluation_job(config: dict, repo_dir: Path) -> Path:
    """기존 예측을 평가한다. 실행 폴더를 지정하지 않으면 먼저 추론한다."""
    return pipeline.run_evaluation_job(
        bind_config(config, repo_dir), repo_dir, run_inference=run_inference_job,
    )
