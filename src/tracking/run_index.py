"""기존 형식과 새 형식의 실행 기록을 Markdown과 CSV로 모은다."""

from pathlib import Path
from urllib.parse import quote

from tracking.layout import evaluation, metadata
from utils.file_io import read_json, write_csv


def _entry(root: Path, run: Path) -> dict:
    record = read_json(metadata(run) / "run.json")
    prov = record.get("provenance") or record
    dataset = prov.get("dataset", "unknown")
    model = record.get("model_id") or prov.get("model", "unknown")
    split = record.get("split", "train")
    kind = record.get("run_kind", run.parent.name)
    execution = (record.get("resumes") or [record])[-1].get("execution", {})
    status = record.get("experiment_status") or record.get("status") or execution.get("status")
    metrics = {}
    if status == "valid":
        status = record.get("status", "completed")
    if kind in {"eval", "infer"}:
        if status == "predicted":
            kind = "infer"
        elif status == "completed":
            kind = "eval"
            metrics = read_json(evaluation(run) / "metrics.json")
    label = run.name
    if not record.get("experiment_name"):
        number = run.name.split("__", 1)[0].removeprefix("run-")
        label = f"{kind}-{number}"

    def log_file(*names):
        folder = run / "logs" if (run / "logs").is_dir() else run
        return next(((folder / f).relative_to(root).as_posix()
                     for f in names if (folder / f).is_file()), "")

    fixed = metrics.get("fixed", {})
    return {
        "experiment": record.get("experiment_name", ""),
        "run": label,
        "id": record.get("run_id") or record.get("id"),
        "kind": kind,
        "record": (metadata(run) / "run.json").relative_to(root).as_posix(),
        "model": model,
        "dataset": dataset,
        "split": split,
        "role": record.get("role") or prov.get("purpose"),
        "status": status,
        "images": record.get("inference_summary", {}).get("images"),
        "AP50-95": metrics.get("coco", {}).get("AP50-95"),
        "AP50": metrics.get("coco", {}).get("AP50"),
        "F1": fixed.get("f1"),
        "FP": fixed.get("fp"),
        "FN": fixed.get("fn"),
        "conf": fixed.get("conf"),
        "iou": fixed.get("iou"),
        "folder": run.relative_to(root).as_posix(),
        "execution_log": log_file("eval.log", "execution.log", "inference.log"),
        "inference_log": log_file("inference.log") if kind == "eval" else "",
        "train_log": log_file("train.log"),
        "dataset_hash": prov.get("dataset_hash"),
        "split_hash": prov.get("split_hash"),
        "weights_sha256": record.get("weights_sha256") or (prov.get("weights") or {}).get("sha256"),
        "mlflow_run_id": record.get("mlflow_run_id"),
    }


def build_index(root: Path) -> Path:
    """실행 원본을 고치지 않고 현재 디스크에 있는 실행과 검증 보고서를 색인한다."""
    rows = [
        _entry(root, path.parent)
        for kind in ("eval", "train", "smoke")
        for path in sorted((root / kind).glob("*/run.json"))
        if not path.parent.is_symlink()
    ]
    rows.extend(
        _entry(root, path.parents[1])
        for base in (root / "train", root / "valid", root)
        for path in sorted(base.glob("*/*/metadata/run.json"))
        if not path.parents[1].is_symlink()
    )
    if not rows:
        raise ValueError(f"실행 기록이 없습니다: {root}")
    write_csv(root / "experiments.csv", list(rows[0]), rows)
    lines = [
        "# 보행자 검출 실험 색인",
        "",
        "[실행 목록과 평가 지표](experiments.csv)",
        "",
        "## 데이터 검증",
        "",
        "| 데이터셋 | train | val | 분할 간 동일 파일 그룹 | 필수 검사 |",
        "|---|---:|---:|---:|---|",
    ]
    reports = root / "data/valid"
    if not reports.is_dir():
        reports = root / "eval/data"  # 이전 실행 폴더
    for path in sorted(reports.glob("*/report.json")):
        report = read_json(path)
        checks, splits = report["checks"], report["splits"]
        train_count = splits.get("train", {}).get("images")
        val_count = splits.get("val", {}).get("images")
        train = f"{train_count:,}" if train_count is not None else "—"
        val = f"{val_count:,}" if val_count is not None else "—"
        lines.append(
            f"| [{report['dataset']}]({quote(str(path.relative_to(root)))}) "
            f"| {train} | {val} "
            f"| {checks['duplicate_content_groups_cross_split']} "
            f"| {'통과' if checks['passed_critical'] else '미통과'} |"
        )
    reviews = sorted((root / "data/train").glob("*/*/reviewed.csv"))
    if reviews:
        lines.extend(["", "## 학습 데이터 검수", ""])
        for path in reviews:
            label = path.parent.relative_to(root / "data/train")
            lines.append(f"- [{label}]({quote(str(path.relative_to(root)))})")
    lines.extend(["", "## 실행 기록", ""])
    if not any(r["kind"] == "eval" and r["status"] == "completed" for r in rows):
        lines.extend(["로컬에 완료된 모델 평가가 없다. 학습 지표는 학습 당시의 분할을 따른다.", ""])
    lines.extend([
        "| 실험 | 실행 | 종류 | 모델 | 분할 | 상태 | 로그 |",
        "|---|---|---|---|---|---|---|",
    ])
    for row in rows:
        logs = " · ".join(
            f"[{name}]({row[key]})"
            for name, key in (("실행", "execution_log"), ("학습", "train_log"), ("추론", "inference_log")) if row[key]
        )
        lines.append(
            f"| {row['experiment']} | [{row['run']}]({quote(row['record'])}) "
            f"| {row['kind']} | {row['model']} | {row['split']} | {row['status']} | {logs} |"
        )
    index = root / "EXPERIMENTS.md"
    index.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return index
