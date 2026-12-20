"""LibreYOLO 에폭 기록을 로컬과 MLflow에서 하나의 지표 이름으로 관리한다."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from utils.file_io import read_csv, read_json, read_jsonl, write_json

# LibreYOLO 1.8의 COCO 호환 별칭. 고정 임계값의 독립 평가에는 적용하지 않는다.
ALIASES = {
    "precision": "mAP50-95",
    "precision(B)": "mAP50-95",
    "recall": "AR100",
    "recall(B)": "AR100",
    "mAP50(B)": "mAP50",
    "mAP50-95(B)": "mAP50-95",
    "AR_max_det": "AR100",
}


def validation_metrics(values: dict) -> dict:
    """같은 에폭·같은 조건에서 원본과 값이 일치하는 호환 키만 제외한다."""
    result = values.copy()
    for alias, target in ALIASES.items():
        if alias == "AR_max_det" and values.get("max_det") != 100:
            continue
        if target in values and alias in values and values[target] == values[alias]:
            del result[alias]
    return result


def _key(key: str) -> str:
    if key.startswith("metrics/"):
        key = "val_" + key[8:].lower().replace("-", "_").replace("(b)", "_b")
    if key.startswith("speed/"):
        key = "val_" + key
    if key.startswith("lr/"):
        key = "learning_rate_" + key[3:]
    return key.replace("/", "_") if key != "time" else "epoch_seconds"


def epoch_row(row: dict) -> dict:
    values = {k[8:]: v for k, v in row.items() if k.startswith("metrics/")}
    unique = validation_metrics(values)
    result = {}
    for key, value in row.items():
        if key.startswith("metrics/") and key[8:] not in unique:
            continue
        if key in {"current_metric_name", "best_metric_name"} and value:
            value = _key(value)
        if (
            key == "current_metric"
            and row.get("current_metric_name") in row
            and row[row["current_metric_name"]] == value
        ):
            continue
        name = _key(key)
        if name in result:
            raise ValueError(f"학습 지표 이름이 겹칩니다: {name}")
        result[name] = value
    return result


def sync_progress(run: Path) -> None:
    """LibreYOLO가 먼저 쓴 행을 원자적으로 합친 뒤 더 이상 필요 없는 입력만 정리한다."""
    native = run / "metrics.jsonl"
    if not native.is_file() or native.is_symlink():
        return
    target = run / "progress.json"
    history = read_jsonl(target) if target.exists() else []
    by_epoch = {row["epoch"]: row for row in history}
    for raw in read_jsonl(native):
        row = epoch_row(raw)
        if by_epoch.setdefault(row["epoch"], row) != row:
            raise ValueError(f"기존 학습 기록과 다른 에폭입니다: {row['epoch']}")
    with NamedTemporaryFile("w", dir=run, encoding="utf-8", delete=False) as stream:
        for row in by_epoch.values():
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    Path(stream.name).replace(target)
    native.unlink()


def compact_exports(run: Path) -> None:
    """별도 내보내기에 고유한 측정값이 있으면 원본을 보존한다."""
    progress = run / "progress.json"
    if not progress.is_file():
        return
    epochs = {row["epoch"]: row for row in read_jsonl(progress)}
    csv_path = run / "results.csv"
    if csv_path.is_file():
        for source in read_csv(csv_path):
            row = epochs.get(int(source["epoch"]), {})
            for key, value in source.items():
                if value == "":
                    continue
                metric = key.removeprefix("metrics/")
                if metric in ALIASES and _key(key) not in row:
                    key = "metrics/" + ALIASES[metric]
                if key == "current_metric" and key not in row:
                    key = source["current_metric_name"]
                actual = row.get(_key(key))
                if key in {"current_metric_name", "best_metric_name"}:
                    value = _key(value)
                if isinstance(actual, (int, float)):
                    value = float(value)
                if actual != value:
                    return
        csv_path.unlink()
    path = run / "summary.json"
    if not path.is_file():
        return
    summary = read_json(path)
    results = summary.get("results") or {}
    rows = results.get("epoch_metrics") or []
    if not rows:
        return
    for item in rows:
        saved = epochs.get(item["epoch"], {})
        expected = epoch_row({
            "train/loss": item["train_loss"], "time": item["epoch_seconds"],
            **{f"lr/{k}": v for k, v in item["lr"].items()},
            **{f"train/{k}_loss": v for k, v in item["train_loss_items"].items()},
            **item["val_metrics"],
        })
        if not expected.items() <= saved.items():
            return
    for key, field in (("epoch_lrs", "lr"), ("epoch_loss_items", "train_loss_items"),
                       ("epoch_losses", "train_loss"), ("val_metrics", "val_metrics")):
        if key in results and results[key] != [r[field] for r in rows]:
            return
    for key in ("epoch_lrs", "epoch_loss_items", "epoch_losses", "val_metrics", "epoch_metrics"):
        results.pop(key, None)
    summary["progress"] = progress.name
    write_json(path, summary)


def merge_log(run: Path) -> None:
    """LibreYOLO가 자체 로거로 남긴 로그도 한 파일에 보존한다."""
    source = run / "train.log"
    if source.is_file() and not source.is_symlink():
        with (run / "log.txt").open("ab") as log:
            log.write(b"\n--- LibreYOLO ---\n")
            log.write(source.read_bytes())
        source.unlink()
