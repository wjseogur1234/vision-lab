"""FiftyOne과 MLflow의 자동 링크. 두 서비스에서 표준 라이브러리만 쓴다."""

import json
import math
import os
import re
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

from tracking.run_identity import CASE_LABELS, run_route

NOTE = "mlflow.note.content"
HEADER = "**Vision Lab** · "
SEPARATOR = "\n\n---"
REVIEW = "**FiftyOne** · "
VIEW_HEADER = "Vision Lab · MLflow\n"
LABELS = {
    "all": "전체 평가", "tp": "정검출 TP", "fp": "오검출 FP", "fn": "미검출 FN",
    **CASE_LABELS,
    "improved": "개선 사례", "degraded": "악화 사례",
}


def _public(name, port):
    base = os.environ.get(name, f"http://127.0.0.1:{port}").rstrip("/")
    url = urlsplit(base)
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.query or url.fragment or any(c.isspace() or c in "()<>\\[]" for c in base)):
        raise ValueError(f"잘못된 공개 주소: {name}")
    return base


def run_url(eid, mid):
    return _public("MLFLOW_PUBLIC_URL", 5000) + "/" + run_route(eid, mid)


def menu(dataset, slugs):
    """실제로 저장된 뷰의 URL 슬러그만 사용한다."""
    base = _public("FIFTYONE_PUBLIC_URL", 5151) + "/datasets/" + quote(dataset, safe="")
    links = [
        f"[{label}]({base}?{urlencode({'view': slugs[key]})})"
        for key, label in LABELS.items() if slugs.get(key)
    ]
    return REVIEW + " · ".join(links) if links else ""


def view_description(old, version, title, url):
    """Keep review comments outside the generated backlink intact."""
    if old.startswith(VIEW_HEADER):
        parts = old.split("\n", 3)
        if len(parts) == 4 and parts[2].startswith(("http://", "https://")):
            old = parts[3].removeprefix("\n")
    return f"{VIEW_HEADER}{title} · {version['run_name']}\n{url}\n\n{old}"


def saved_view_url(uri, dataset, name):
    details = saved_view_details(uri, dataset, name)
    return details["href"] if details else None


def _metrics(values, kind, split):
    """Use the same MLflow response as the link. Never recompute over a filtered view."""
    prefix = f"eval/{split}" if kind == "eval" else "delta"
    coco = prefix if kind == "eval" else "delta/coco"
    keys = {"map": f"{coco}/AP50-95", "ap50": f"{coco}/AP50"}
    for key in ("f1", "precision", "recall", "tp", "fp", "fn"):
        keys[key] = f"{prefix}/fixed/{key}"
    by_name = {entry["key"]: entry["value"] for entry in values}
    return {
        label: value for label, key in keys.items()
        if isinstance(value := by_name.get(key), (int, float)) and math.isfinite(value)
    }


def saved_view_details(uri, dataset, name):
    """Return metrics and a verified URL for exactly one registered Saved View."""
    if not name:
        return None
    owners = [
        (kind, version)
        for group, kind in (("evaluations", "eval"), ("comparisons", "compare"))
        for version in dataset.info.get(group, {}).values()
        if name in version.get("views", {}).values()
    ]
    if len(owners) != 1:
        return None
    kind, version = owners[0]
    mid = version.get("mlflow_run_id")
    if not version.get("run_id") or not isinstance(mid, str) or not re.fullmatch("[0-9a-f]{32}", mid):
        return None
    try:
        description = dataset.get_saved_view_info(name).get("description") or ""
        lines = description.split("\n", 3)
        if len(lines) < 3 or not description.startswith(VIEW_HEADER):
            return None
        # A user can edit the description. Derive the destination from MLflow.
        eid, _, metrics = _verified_run(uri, version, kind, timeout=3)
        expected = run_url(eid, mid)
        if lines[2] != expected:
            return None
        split = version.get("split", "val")
        return {
            "href": expected, "kind": kind, "split": split,
            "metrics": _metrics(metrics, kind, split),
            "conf": version.get("conf"), "iou": version.get("iou"),
            "views": version["views"],
        }
    except (OSError, KeyError, ValueError):
        # A deleted view or an unavailable Run must not interrupt image review.
        return None


def existing_menu(note):
    """접힌 설명에서도 보이도록 첫 문단에 둔다. 이전 두 번째 문단도 읽는다."""
    if note.startswith(HEADER) and SEPARATOR in note:
        parts = note.removeprefix(HEADER).partition(SEPARATOR)[0].split("\n\n")
        for part in parts[:2]:
            if part.startswith(REVIEW):
                return part
    return ""


def with_menu(note, line):
    """사용자 메모와 다른 실행 링크를 그대로 두고 검수 링크만 교체한다."""
    if not note.startswith(HEADER) or SEPARATOR not in note:
        raise ValueError("Vision Lab 자동 구간이 없습니다")
    auto, _, user = note.removeprefix(HEADER).partition(SEPARATOR)
    if previous := existing_menu(note):
        auto = "\n\n".join(p for p in auto.split("\n\n") if p != previous)
    updated = HEADER + (line + "\n\n" if line else "") + auto + SEPARATOR + user
    if len(updated) > 8000:
        raise ValueError("MLflow 설명 길이 초과")
    return updated


def _verified_run(uri, version, kind, *, timeout):
    """두 이동 방향에 같은 실행 ID, 상태 및 작업 종류 검사를 적용한다."""
    mid = version["mlflow_run_id"]
    base = uri.rstrip("/") + "/api/2.0/mlflow/runs/"
    with urlopen(base + "get?" + urlencode({"run_id": mid}), timeout=timeout) as response:
        run = json.load(response)["run"]
    info = run["info"]
    tags = {item["key"]: item["value"] for item in run["data"]["tags"]}
    if (info["run_id"] != mid
            or info["lifecycle_stage"] != "active" or info["status"] != "FINISHED"
            or (tags.get("local.run_id") or tags.get("run_id")) != version["run_id"]
            or tags.get("kind") != kind or tags.get("experiment.status") == "invalid"):
        raise ValueError(f"검수 대상과 다른 MLflow Run: {mid}")
    return info["experiment_id"], tags, run["data"].get("metrics", [])


def sync_menu(uri, version, kind, eid, line):
    """등록 직전 서버의 ID, 상태와 최신 메모를 다시 대조한다."""
    mid = version["mlflow_run_id"]
    current_eid, tags, _ = _verified_run(uri, version, kind, timeout=10)
    if current_eid != eid:
        raise ValueError(f"검수 대상과 다른 MLflow Run: {mid}")
    old = tags.get(NOTE, "")
    updated = with_menu(old, line)
    if old == updated:
        return False
    body = json.dumps({"run_id": mid, "key": NOTE, "value": updated}).encode()
    url = uri.rstrip("/") + "/api/2.0/mlflow/runs/set-tag"
    request = Request(url, body, {"Content-Type": "application/json"})
    with urlopen(request, timeout=10):
        return True
