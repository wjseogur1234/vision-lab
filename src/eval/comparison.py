"""완료된 두 평가의 조건을 검증하고 지표와 탐지 사례를 비교한다."""

import logging
from pathlib import Path

from data.execution import evaluation_input
from data.registry import Registry
from eval import slices as eval_slices
from eval.detection_comparison import compare_images, verified_rows
from tracking import layout, mlflow_views, provenance, run_catalog, rundir, session
from tracking.eval import log_comparison
from tracking.schema import BEST_CONF_KEYS, COCO_KEYS, FIXED_KEYS, LATENCY_KEYS, NEGATIVE_KEYS
from utils.file_io import read_json, sha256_file, write_csv, write_json, write_yaml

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


def _same_dataset(a, b):
    if a == b:
        return True
    registry = Registry.load()
    if not registry.candidates(a) or not registry.candidates(b):
        return False
    return registry.lookup(a)["uid"] == registry.lookup(b)["uid"]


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
        if key == "dataset" and _same_dataset(val_a, val_b):
            continue
        if val_a != val_b or val_a in ("", "unknown") or (key in cond_a and val_a is None):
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
    if info.get("kind") != "eval" or info.get("status") != "completed":
        raise ValueError(
            f"완료되지 않은 평가 Run은 비교할 수 없습니다: {run_dir} (status={info.get('status')})"
        )
    if info.get("experiment_status") == "invalid":
        raise ValueError(f"invalid 처리된 평가 Run은 비교할 수 없습니다: {run_dir}")
    path = layout.evaluation(run_dir) / "metrics.json"
    if not info.get("metrics_sha256") or sha256_file(path) != info["metrics_sha256"]:
        raise ValueError(f"평가 지표 해시를 확인할 수 없습니다: {run_dir}")
    metrics = read_json(path)
    lat_path = run_dir / "profiling/latency.json"
    if not lat_path.is_file():
        lat_path = run_dir / "latency.json"
    latency = read_json(lat_path) if lat_path.is_file() else None
    return info, metrics, latency


def _validate_input(info, metrics, dataset, split, conf_fixed, iou_match):
    if info.get("task") != "detect" or info["splits"] != [split] or info["split"] != split:
        raise ValueError("비교 작업 또는 데이터 분할 불일치")
    source = info["source_model"]
    checkpoint = Path(source["checkpoint_path"])
    if (
        not checkpoint.is_file()
        or source["sha256"] != sha256_file(checkpoint)
        or not source["sha256"].startswith(info["weights_sha256"])
        or checkpoint.resolve() != Path(info["weights"]).resolve()
    ):
        raise ValueError(f"체크포인트 출처 또는 해시 불일치: {checkpoint}")
    if source["type"] == "local":
        training = Path(info["train_run_dir"])
        if (
            not checkpoint.resolve().is_relative_to(training.resolve())
            or source["run_id"] != rundir.read_record(training)["run_id"]
        ):
            raise ValueError("체크포인트의 학습 실행 불일치")

    saved = info["dataset_info"]
    for key in ("name", "version", "split_hash"):
        if key == "name" and _same_dataset(saved[key], dataset[key]):
            continue
        if saved[key] != dataset[key] or saved[key] in ("", None, "unknown"):
            raise ValueError(f"데이터 버전 불일치: {key}")
    for ref in ("", "images"):
        left, right = saved["dvc"], dataset["dvc"]
        if ref:
            left, right = left.get(ref, {}), right.get(ref, {})
        if left.get("content_hash") != right.get("content_hash"):
            raise ValueError("DVC 데이터 버전 불일치")
    annotation_hash = dataset["annotations"][split]
    if (
        saved["annotations"][split] != annotation_hash
        or info["annotation_sha256"] != annotation_hash[:12]
    ):
        raise ValueError("정답 파일 해시 불일치")
    protocol = info["protocol"]
    if not all(protocol.get(k) for k in ("evaluator", "implementation_sha256", "faster_coco_eval")):
        raise ValueError("평가 구현 버전 누락")
    if (protocol["conf_fixed"], protocol["iou_match"]) != (conf_fixed, iou_match):
        raise ValueError("고정 신뢰도 또는 IoU 설정 불일치")
    if (metrics["fixed"]["conf"], metrics["fixed"]["iou"]) != (conf_fixed, iou_match):
        raise ValueError("고정 신뢰도 또는 IoU 결과 불일치")
    expected = {
        "dataset": dataset["name"], "dataset_hash": dataset["version"],
        "split": split, "split_hash": dataset["split_hash"],
        "conf_fixed": conf_fixed, "iou_match": iou_match,
        **{k: info["inference"][k] for k in ("conf", "iou", "max_det", "imgsz")},
    }
    if not _same_dataset(metrics["conditions"].get("dataset"), dataset["name"]) or any(
        metrics["conditions"].get(k) != v for k, v in expected.items() if k != "dataset"
    ):
        raise ValueError("실행 기록과 평가 지표의 조건 불일치")


def _source(directory: Path, record: dict) -> dict:
    return {
        **record["source_model"],
        "model_id": record["model_id"],
        "evaluation_run_id": record["run_id"],
        "evaluation_run_name": directory.name,
        "evaluation_path": str(directory),
        "evaluation_mlflow_run_id": record.get("mlflow_run_id"),
        "metrics_sha256": record["metrics_sha256"],
        "predictions_sha256": record["predictions_sha256"],
        "matches_sha256": record["matches_sha256"],
    }


def compare_runs(
    run_a_dir: Path,
    run_b_dir: Path,
    *,
    dataset_dir: Path,
    output_root: Path = Path("outputs/workspace/detect"),
    split: str | None = None,
    conf_fixed: float = 0.25,
    iou_match: float = 0.50,
    max_improved: int = 10,
    max_degraded: int = 10,
    config: dict | None = None,
    overrides: list[str] | None = None,
) -> Path:
    """독립적으로 완료한 평가 A와 B를 검증하고 B − A를 새 실행에 쓴다."""
    run_a_dir, run_b_dir = run_catalog.resolve(run_a_dir), run_catalog.resolve(run_b_dir)
    info_a, metrics_a, lat_a = load_completed_run(run_a_dir)
    info_b, metrics_b, lat_b = load_completed_run(run_b_dir)
    if info_a["run_id"] == info_b["run_id"]:
        raise ValueError("서로 다른 두 평가 실행을 지정하세요.")
    for key in ("class_map", "annotation_sha256", "protocol"):
        if not info_a.get(key) or info_a[key] != info_b.get(key):
            raise ValueError(f"평가 조건이 다릅니다: {key}")
    split = split or info_a["split"]
    if info_a["split"] != split or info_b["split"] != split:
        raise ValueError("비교 분할 불일치")
    annotation_path = dataset_dir / "annotations" / f"{split}.json"
    if not annotation_path.is_file():
        raise FileNotFoundError(f"비교할 정답 파일이 없습니다: {annotation_path}")
    tags = provenance.collect(dataset_dir, Path.cwd())
    dataset = provenance.dataset_info(dataset_dir, Path.cwd(), tags)
    inputs = evaluation_input(dataset_dir, Path.cwd(), split, info_a["class_map"])
    for info, metrics in ((info_a, metrics_a), (info_b, metrics_b)):
        _validate_input(info, metrics, dataset, split, conf_fixed, iou_match)
        if inputs:
            from tracking.run_inputs import checked_inputs, load_inputs

            actual = inputs["evaluation"]
            prior = info.get("dataset_inputs", {}).get("evaluation")
            if prior:
                if any(prior[k] != actual[k] for k in ("uid", "input_digest")):
                    raise ValueError("평가 입력 지문 불일치")
            else:
                run = run_a_dir if info is info_a else run_b_dir
                rows = checked_inputs(layout.metadata(run) / "run.json", info, load_inputs(Path.cwd()))
                if not rows or any(r["uid"] != actual["uid"] for r in rows):
                    raise ValueError("평가 입력 연결 미검증")
            if metrics["counts"]["images"] != actual["images"]:
                raise ValueError("부분 평가를 전체 평가와 비교할 수 없습니다.")

    comparison = compare_metrics(
        run_a_dir, run_b_dir, metrics_a, metrics_b, run_a_info=info_a, run_b_info=info_b,
        latency_a=lat_a, latency_b=lat_b,
    )
    coco = read_json(annotation_path)
    rows = compare_images(
        verified_rows(run_a_dir, info_a, metrics_a, coco),
        verified_rows(run_b_dir, info_b, metrics_b, coco),
        max_improved=max_improved, max_degraded=max_degraded,
    )
    settings = config or {
        "task": "detect", "kind": "compare", "run_a": str(run_a_dir), "run_b": str(run_b_dir),
        "dataset": {"dir": str(dataset_dir), "split": split},
        "evaluation": {"confidence_threshold": conf_fixed, "iou_threshold": iou_match},
        "comparison": {"aggregate_metric": "map50_95", "sample_metric": "f1",
                       "max_improved": max_improved, "max_degraded": max_degraded},
        "tracking": {"kind": "none"}, "output_root": str(output_root),
    }
    experiment = layout.experiment_name(settings, "compare", dataset=dataset["name"])
    run, fields = layout.allocate(Path(output_root), experiment, "compare")
    record = {
        **fields, **tags, "task": "detect", "splits": [split], "split": split,
        "run_dir": rundir.relative_path(run, Path.cwd()), "dataset_info": dataset,
        "protocol": info_a["protocol"], "comparison": settings["comparison"],
        "annotation_sha256": info_a["annotation_sha256"], "class_map": info_a["class_map"],
        "source_models": {
            "run_a": _source(run_a_dir, info_a), "run_b": _source(run_b_dir, info_b),
        },
    }
    if inputs:
        if inputs["evaluation"]["profile"] == "smoke":
            raise ValueError("정식 비교에서 smoke 입력을 제외합니다.")
        record["dataset_inputs"] = inputs
    with (
        rundir.lock(run),
        mlflow_views.on_finish(run, settings["tracking"]),
        session.execution_log(run, phase="compare"),
    ):
        try:
            rundir.write_record(run, record)
            write_yaml(run / ".hydra/config.yaml", settings)
            write_yaml(run / ".hydra/overrides.yaml", overrides or [])
            logger.info("평가 비교 시작: %s → %s", run_a_dir, run_b_dir)
            if info_a.get("slices_sha256") and info_b.get("slices_sha256"):
                if info_a.get("metadata_build_hash") != info_b.get("metadata_build_hash"):
                    raise ValueError("조건별 집계의 메타데이터 버전 불일치")
                for folder, info in ((run_a_dir, info_a), (run_b_dir, info_b)):
                    if sha256_file(folder / "slices.csv") != info["slices_sha256"]:
                        raise ValueError("조건별 집계 해시 불일치")
                eval_slices.compute_slices_delta(
                    run_a_dir / "slices.csv", run_b_dir / "slices.csv", run / "slices_delta.csv"
                )
            comparison["images"] = {
                name: sum(r["category"] == name for r in rows)
                for name in ("improved", "degraded", "unchanged")
            }
            comparison["aggregate_metric"] = "AP50-95"
            comparison["sample_metric"] = "f1"
            write_csv(run / "comparison.csv", list(rows[0]), rows)
            write_json(run / "metrics.json", comparison)
            record["comparison_sha256"] = sha256_file(run / "comparison.csv")
            record["metrics_sha256"] = sha256_file(run / "metrics.json")
            if settings["tracking"]["kind"] == "mlflow":
                log_comparison(
                    settings["tracking"]["uri"], run, record, comparison,
                    log_artifacts=settings["tracking"].get("log_artifacts", True),
                )
            logger.info("비교 완료: %s (ΔAP50-95=%s)", run, comparison["coco"]["AP50-95"]["delta"])
            session.finish_run(run, record)
            return run
        except (Exception, KeyboardInterrupt) as error:
            logger.exception("비교 실패: %s", run)
            session.finish_run(run, record, error=error)
            raise
