"""검출 실행의 Markdown·CSV 목록과 알아보기 쉬운 로그 링크를 만든다."""

import os
from pathlib import Path
from urllib.parse import quote

from tracking.schema import sanitize_token, shorten_dataset_name, shorten_model_id
from utils.file_io import read_json, write_csv

LEGACY = {"detect-person-all-640", "detect-person-110-100k-640", "person-mini"}


def _link_log(root: Path, target: Path, stem: str) -> str:
    if not target.is_file():
        return ""
    alias = root / "logs" / f"{stem}__{target.name}"
    alias.parent.mkdir(exist_ok=True)
    relative = Path(os.path.relpath(target, alias.parent))
    if not alias.is_symlink() or alias.readlink() != relative:
        alias.symlink_to(relative)
    return alias.relative_to(root).as_posix()


def _entry(root: Path, run: Path) -> dict:
    record = read_json(run / "run.json")
    prov = record.get("provenance", record)
    dataset = prov["dataset"]
    short = shorten_dataset_name(dataset)
    if dataset in LEGACY:
        short += "-3split"
    model = record.get("model_id") or prov["model"]
    split = record.get("split", "train")
    kind = run.parent.name
    execution = (record.get("resumes") or [record])[-1].get("execution", {})
    status = record.get("experiment_status") or record.get("status") or execution.get("status")
    metrics = {}
    if kind == "eval":
        if status == "predicted" or (run.name.endswith("__infer") and status != "completed"):
            kind = "infer"
        elif status == "completed":
            metrics = read_json(run / "metrics.json")
    number = run.name.split("__", 1)[0].removeprefix("run-")
    label = f"{kind}-{sanitize_token(number)}"
    stem = "__".join([label, shorten_model_id(model), short])
    if run.parent.name == "eval":
        stem += f"__{sanitize_token(split)}"
    fixed = metrics.get("fixed", {})
    return {
        "run": label,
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
        "execution_log": _link_log(root, run / "execution.log", stem),
        "train_log": _link_log(root, run / "train.log", stem),
        "dataset_hash": prov.get("dataset_hash"),
        "split_hash": prov.get("split_hash"),
        "weights_sha256": record.get("weights_sha256"),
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
    if not rows:
        raise ValueError(f"실행 기록이 없습니다: {root}")
    write_csv(root / "experiments.csv", list(rows[0]), rows)
    lines = [
        "# 보행자 검출 실험 색인",
        "",
        "[실행 목록과 평가 지표](experiments.csv) · [로그](logs/)",
        "",
        "## 데이터 검증",
        "",
        "| 데이터셋 | train | val | 분할 간 동일 파일 그룹 | 필수 검사 |",
        "|---|---:|---:|---:|---|",
    ]
    for path in sorted((root / "eval/data").glob("*/report.json")):
        report = read_json(path)
        checks, splits = report["checks"], report["splits"]
        lines.append(
            f"| [{report['dataset']}]({quote(str(path.relative_to(root)))}) "
            f"| {splits['train']['images']:,} | {splits['val']['images']:,} "
            f"| {checks['duplicate_content_groups_cross_split']} "
            f"| {'통과' if checks['passed_critical'] else '미통과'} |"
        )
    lines.extend(["", "## 실행 기록", ""])
    if not any(r["run"].startswith("eval-") and r["status"] == "completed" for r in rows):
        lines.extend(["로컬에 완료된 모델 평가가 없다. 학습 지표는 학습 당시의 분할을 따른다.", ""])
    lines.extend([
        "| 실행 | 모델 | 데이터셋 | 분할 | 목적 | 상태 | 로그 |",
        "|---|---|---|---|---|---|---|",
    ])
    for row in rows:
        logs = " · ".join(
            f"[{name}]({row[key]})"
            for name, key in (("실행", "execution_log"), ("학습", "train_log")) if row[key]
        )
        lines.append(
            f"| [{row['run']}]({quote(row['folder'])}/run.json) | {row['model']} "
            f"| {row['dataset']} | {row['split']} | {row['role']} | {row['status']} | {logs} |"
        )
    index = root / "EXPERIMENTS.md"
    index.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return index
