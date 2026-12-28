"""완료된 검출 평가와 비교 기록에서 데이터셋별 보고서를 만든다."""

import csv
import json
import logging
import math
import os
from collections import defaultdict
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

from tracking import layout
from tracking.lineage import render_lineage
from utils.file_io import read_csv, read_json, sha256_file

logger = logging.getLogger(__name__)

SETTINGS = ("imgsz", "conf", "iou", "max_det", "conf_fixed", "iou_match")
PROTOCOL = (*SETTINGS, "evaluator", "implementation_sha256", "faster_coco_eval")
VERSION = ("dataset_hash", "splits", "split_hash", "annotation_sha256")
SCORES = ("AP50-95", "AP50", "AP_small", "precision", "recall", "f1", "tp", "fp", "fn")
COLUMNS = (
    "run_name", "created_at", "finished_at", "experiment_name", "status", "report_status",
    "model_id", "role", "dataset", *VERSION,
    "images", *SCORES, "mean_ms", "p95_ms", *PROTOCOL, "source_checkpoint",
    "source_checkpoint_sha256", "run_id", "mlflow_run_id", "record", "metrics",
    "dataset_uid", "release_key", "input_status", "input_digest",
)


def _publish(path: Path, text: str) -> None:
    if path.is_file() and not path.is_symlink() and path.read_bytes() == text.encode("utf-8"):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_bytes(text.encode("utf-8"))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _csv(columns, rows):
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def _link(text, path):
    return f"[{text}]({quote(str(path))})"


def _score(number, signed=False):
    if number is None:
        return "—"
    return f"{number * 100:+.2f}" if signed else f"{number:.2%}"


def _result(root, folder, entry):
    record = root / entry["record"]
    run = record.parent
    if run.name == "metadata":
        run = run.parent
    info = read_json(record)
    row_protocol = json.dumps(
        [info.get("protocol"), info.get("class_map")], sort_keys=True, separators=(",", ":")
    )
    metrics = layout.evaluation(run) / "metrics.json"
    row = dict(
        entry, model_id=info.get("model_id") or entry["model"], role=info.get("role"),
        record=os.path.relpath(record, folder), report_status=entry["status"],
        protocol_group=row_protocol,
    )
    dataset = info.get("dataset")
    if isinstance(dataset, dict):
        row["dataset_hash"] = row["dataset_hash"] or dataset.get("version")
        row["split_hash"] = row["split_hash"] or dataset.get("split_hash")
    if entry["status"] != "completed":
        return row
    try:
        if info.get("metrics_sha256") and sha256_file(metrics) != info["metrics_sha256"]:
            raise ValueError("지표 해시 불일치")
        data = read_json(metrics)
        row["metrics"] = os.path.relpath(metrics, folder)
        conditions = data["conditions"]
        expected = {
            "dataset": entry["dataset"], "split": entry["splits"],
            "dataset_hash": row["dataset_hash"], "split_hash": row["split_hash"],
        }
        if any(value and conditions.get(k) != value for k, value in expected.items()):
            raise ValueError("데이터셋 또는 분할 불일치")
        if entry["kind"] == "compare":
            if not data.get("conditions_matched"):
                raise ValueError("비교 조건 불일치")
            row["a"] = data["run_a"]["model_id"]
            row["b"] = data["run_b"]["model_id"]
            for key in ("AP50", "AP50-95", "precision", "recall", "fp", "fn"):
                section = "coco" if key.startswith("AP") else "fixed"
                row[key] = data[section].get(key, {}).get("delta")
                if row[key] is None and key in ("AP50", "precision"):
                    continue
                if not math.isfinite(row[key]):
                    raise ValueError("비교 지표 오류")
        else:
            row.update({key: conditions[key] for key in SETTINGS})
            protocol = info.get("protocol") or {}
            for key in ("evaluator", "implementation_sha256", "faster_coco_eval"):
                row[key] = protocol.get(key)
            row["annotation_sha256"] = info.get("annotation_sha256")
            row["images"] = data["counts"]["images"]
            scores = {**data["coco"], **data["fixed"]}
            if not isinstance(row["images"], int) or not math.isfinite(scores["AP50-95"]):
                raise ValueError("AP50-95 오류")
            for key in SCORES:
                value = scores.get(key)
                row[key] = value if value is not None and math.isfinite(value) else None
            figures = layout.artifacts(run) / "figures"
            row["charts"] = [
                _link(label, os.path.relpath(figures / name, folder))
                for label, name in (("PR", "pr_curve.png"), ("혼동행렬", "confusion_matrix.png"))
                if (figures / name).is_file()
            ]
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        logger.warning("보고서 집계 제외 %s (%s)", metrics, error)
        row["report_status"] = "unavailable"
        return row

    row["slices_sha256"] = info.get("slices_sha256")
    latency = run / "profiling/latency.json"
    if latency.is_file():
        try:
            timing = read_json(latency)
            row.update({key: timing.get(key) for key in ("mean_ms", "p95_ms")})
        except (OSError, ValueError, AttributeError):
            logger.warning("지연 시간 누락 %s", latency)
    tracking = info.get("mlflow") or {}
    if tracking.get("experiment_id") and tracking.get("run_id"):
        row["mlflow"] = (f"http://127.0.0.1:5000/#/experiments/{tracking['experiment_id']}"
                         f"/runs/{tracking['run_id']}")
    return row


def _links(row):
    links = [_link(row["run_name"], row["record"])]
    if row["report_status"] == "completed":
        links.append(_link("지표", row["metrics"]))
        links.extend(row.get("charts", []))
        if row.get("mlflow"):
            links.append(f"[MLflow]({row['mlflow']})")
    return " · ".join(links)


def _metadata_page(name, folder, rows):
    lines = [f"# {name} · 조건별 검출 성능 정량 평가", "", "[정량 평가 순위](leaderboard.md)", "",
             "Δ는 해당 조건의 AP50에서 같은 실행의 전체 AP50을 뺀 값입니다(%p).",
             "missing은 메타데이터 누락입니다. 조건 간 표본이 겹칠 수 있습니다.", ""]
    for row in rows:
        result = (folder / row["metrics"]).parent
        slices = result / "slices.csv"
        lines.extend([f"## {row['model_id']} · {row['splits']}", "", _links(row), ""])
        try:
            if row["slices_sha256"] and sha256_file(slices) != row["slices_sha256"]:
                raise ValueError("슬라이스 해시 불일치")
            details = read_csv(slices)
            table = []
            for item in details:
                if item["slice_key"] not in {"source", "time_of_day", "weather"}:
                    continue
                label = item["slice_value"].replace("|", "&#124;")
                if item.get("low_sample") == "true":
                    label += " (소표본)"
                ap, precision, recall = (
                    float(item[k]) if item[k] else None for k in ("AP50", "precision", "recall")
                )
                delta = ap - row["AP50"] if ap is not None and row["AP50"] is not None else None
                table.append(
                    f"| {item['slice_key']} | {label} | {item['images']} | {item['gt']} | "
                    f"{_score(ap)} | {_score(delta, True)} | {_score(precision)} | "
                    f"{_score(recall)} | {item['fp']} | {item['fn']} |"
                )
        except (OSError, ValueError, KeyError, TypeError, csv.Error):
            lines.extend(["조건별 지표가 없거나 파일을 확인할 수 없습니다.", ""])
            continue
        links = [_link("전체 조건 CSV", os.path.relpath(slices, folder))]
        cases = result / "qualitative/cases.csv"
        if cases.is_file():
            links.append(_link("정성 평가용 검수 사례", os.path.relpath(cases, folder)))
        lines.extend([" · ".join(links), ""])
        if table:
            lines.extend(["| 구분 | 조건 | 이미지 | GT | AP50 | Δ | 정밀도 | 재현율 | FP | FN |",
                          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|", *table, ""])
    return "\n".join(lines) + "\n"


def _page(name, rows, comparison=False):
    title = "모델별 정량 평가 결과 비교" if comparison else "정량 평가 순위"
    lines = [f"# {name} · {title}", "",
             ("[전체](../index.md) · [평가 목록](summary.csv) · "
             "[순위](leaderboard.md) · [조건별 성능](metadata.md) · [비교](comparison.md)"), ""]
    groups = defaultdict(list)
    for r in rows:
        if r["report_status"] != "completed":
            lines.append(f"- {r['report_status']} · {r['model_id'] or '비교'} · {_links(r)}")
            continue
        if r.get("input_status") in {"unverified", "conflict"}:
            lines.append(f"- 입력 확인 필요 · {r['run_name']} · {_links(r)}")
            continue
        identity = (r.get("dataset_uid"), r.get("input_digest"), r.get("protocol_group"))
        if comparison:
            groups[(r["splits"], r["dataset_hash"], *identity)].append(r)
        else:
            key = tuple(r.get(k) for k in (*VERSION, *PROTOCOL))
            if any(x in (None, "", "unknown") for x in key):
                key += (r["run_name"],)
            groups[key + identity].append(r)
    if not groups:
        lines.append("완료된 결과가 없습니다.")
    for group in groups.values():
        first = group[0]
        lines.extend(["", f"## {first['splits']} · {first['dataset_hash']}", ""])
        if comparison:
            lines += ["변화량은 B에서 A를 뺀 값입니다. AP, 정밀도, 재현율은 %p 단위입니다.", "",
                      "| A → B | ΔAP50 | ΔAP50–95 | Δ정밀도 | Δ재현율 | ΔFP | ΔFN | 실행 |",
                      "|---|---:|---:|---:|---:|---:|---:|---|"]
            for r in group:
                lines.append(f"| {r['a']} → {r['b']} | {_score(r['AP50'], True)} | "
                             f"{_score(r['AP50-95'], True)} | {_score(r['precision'], True)} | "
                             f"{_score(r['recall'], True)} | {r['fp']:+,.0f} | {r['fn']:+,.0f} | "
                             f"{_links(r)} |")
        else:
            lines += [f"{first['images']:,}장 · 분할 {first['split_hash']} · "
                      f"정답 {str(first['annotation_sha256'])[:12]} · "
                      f"평가 코드 {str(first['implementation_sha256'])[:12]} · "
                      + " · ".join(f"{k} {first[k]}" for k in SETTINGS), "",
                      "| 순위 | 모델 | mAP@50 | 정밀도 | 재현율 | F1 | AP50–95 | 실행 |",
                      "|---:|---|---:|---:|---:|---:|---:|---|"]
            ranked = sorted(group, key=lambda x: x["AP50"] if x["AP50"] is not None else -1,
                            reverse=True)
            for rank, r in enumerate(ranked, 1):
                values = " | ".join(_score(r[k]) for k in
                                    ("AP50", "precision", "recall", "f1", "AP50-95"))
                position = rank if r["AP50"] is not None else "—"
                lines.append(f"| {position} | {r['model_id']} | {values} | {_links(r)} |")
    return "\n".join(lines) + "\n"


def publish_reports(root: Path, entries: list[dict]) -> None:
    """실행 색인과 같은 잠금 안에서 원본을 읽고 목록을 마지막에 공개한다."""
    reports = root.parent.parent / "reports"
    if reports.is_symlink():
        raise ValueError("보고서 폴더는 심볼릭 링크를 사용할 수 없습니다.")
    try:
        _publish(reports / "lineage.md", render_lineage(root, entries))
    except Exception:
        logger.exception("통합 실험 색인 갱신 실패")
    datasets = defaultdict(list)
    for entry in entries:
        name = entry["dataset"]
        if entry["kind"] not in ("eval", "compare") or not name or entry.get("dataset_profile") == "smoke":
            continue
        if Path(name).name != name or name in (".", "..", "cross-dataset"):
            logger.warning("보고서 폴더명 확인 필요 %r", name)
            continue
        folder = reports / name
        if folder.is_symlink() or (
            folder.exists() and not (folder / ".auto-index").is_file()
            and (not folder.is_dir() or any(folder.iterdir()))
        ):
            logger.warning("기존 보고서 경로 보존 %s", folder)
            continue
        datasets[name].append(_result(root, folder, entry))

    index = ["# 보행자 검출 정량 평가 색인", "",
             ("[학습 → 평가 → 비교](lineage.md) · [전체 실행](../runs/detect/experiments.csv) · "
             "[데이터셋별 정량 평가 결과 (AP50 및 AP50–95)](cross-dataset/generalization.csv)"), "",
             "검증 지표와 조건별 성능은 정량 평가 결과입니다. 검수 사례는 정성 평가에 사용할 자료입니다.", "",
             "평가와 비교는 집계 가능한 완료 건수입니다. 진행 중인 실행은 각 표에서 확인하세요.",
             "", "| 데이터셋 | 평가 | 비교 | 진행 중 | 이미지 수 | 결과 |",
             "|---|---:|---:|---:|---:|---|"]
    if (reports / "cross-dataset").is_symlink():
        raise ValueError("cross-dataset 폴더는 심볼릭 링크를 사용할 수 없습니다.")
    cross = {}
    columns = ("model_id", "source_checkpoint_sha256", "splits", *PROTOCOL)
    datasets_seen = set()
    for name, rows in sorted(datasets.items()):
        folder = reports / name
        evaluations = [r for r in rows if r["kind"] == "eval"]
        comparisons = [r for r in rows if r["kind"] == "compare"]
        _publish(folder / ".auto-index", "tracking.dataset_reports\n")
        _publish(folder / "summary.csv", _csv(COLUMNS, evaluations))
        _publish(folder / "leaderboard.md", _page(name, evaluations))
        _publish(folder / "comparison.md", _page(name, comparisons, True))
        valid = [r for r in evaluations if r["report_status"] == "completed"]
        _publish(folder / "metadata.md", _metadata_page(name, folder, valid))
        count = sum(r["report_status"] == "completed" for r in comparisons)
        running = sum(r["status"] == "running" for r in rows)
        sizes = ", ".join(f"{n:,}" for n in sorted({r["images"] for r in valid})) or "—"
        links = " · ".join(_link(label, Path(name) / file) for label, file in
                           (("순위", "leaderboard.md"), ("조건별 성능", "metadata.md"),
                            ("비교", "comparison.md"),
                            ("CSV", "summary.csv")))
        index.append(f"| {name} | {len(valid)} | {count} | {running} | {sizes} | {links} |")
        # 같은 조건의 반복 평가는 가장 최근 완료본만 가로 표에 싣는다.
        for r in sorted(valid, key=lambda row: row["finished_at"] or row["run_name"]):
            if r.get("input_status") in {"unverified", "conflict"}:
                continue
            key = (*[r.get(k) for k in columns], r.get("protocol_group"))
            if any(r.get(k) in (None, "", "unknown") for k in (*columns, *VERSION)):
                continue
            label = f"{name}@{r['dataset_hash']}/{r['split_hash']}/{r['annotation_sha256'][:12]}"
            datasets_seen.add(label)
            item = cross.setdefault(key, dict(zip(columns, key)))
            item[label + "_AP50"] = r["AP50"]
            item[label + "_AP50-95"] = r["AP50-95"]
            item[label + "_run"] = r["run_name"]
    fields = [label + suffix for label in sorted(datasets_seen)
              for suffix in ("_AP50", "_AP50-95", "_run")]
    _publish(
        reports / "cross-dataset/generalization.csv", _csv([*columns, *fields], cross.values())
    )
    refs = [
        row for rows in datasets.values() for row in rows
        if row.get("input_status") == "verified"
    ]
    if refs or (reports / "dataset-inputs.csv").is_file():
        _publish(reports / "dataset-inputs.csv", _csv(
            ("dataset_uid", "release_key", "dataset", "run_id", "mlflow_run_id",
             "kind", "run_name", "report_status"), refs,
        ))
        index.extend(["", "[릴리스별 실행 조회](dataset-inputs.csv)"])
    _publish(reports / "index.md", "\n".join(index) + "\n")
