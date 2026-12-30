"""기존 MLflow Run에 실행 파일과 양방향 탐색 링크를 연결한다."""

import fcntl
import json
import logging
import os
import re
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from mlflow import MlflowClient

from tracking import common, layout, run_archive, rundir
from tracking.review_links import HEADER, NOTE, SEPARATOR, existing_menu
from tracking.run_identity import browser_url, run_route
from utils.file_io import read_json, read_yaml, sha256_file

logger = logging.getLogger(__name__)
RESULTS = {
    "train": ("progress.json", "summary.json", "status.json"),
    "infer": ("predictions.json", "profiling/latency.json"),
    "eval": ("metrics.json", "per_image.csv", "slices.csv", "profiling/latency.json"),
    "compare": ("metrics.json", "comparison.csv", "slices_delta.csv"),
}
TITLES = {"train": "학습", "infer": "추론", "eval": "평가", "compare": "비교"}


def experiments_route(ids) -> str:
    """MLflow 3.18의 Compare Experiments 화면. 브라우저의 호스트와 포트를 유지한다."""
    ids = sorted(set(ids))
    if len(ids) == 1:
        return f"#/experiments/{ids[0]}"
    value = quote(json.dumps(ids, separators=(",", ":")))
    return f"#/compare-experiments/s?experiments={value}"


def _route(record: dict) -> str:
    tracking = record["mlflow"]
    return run_route(tracking["experiment_id"], tracking["run_id"])


def _sources(record):
    """로컬 UUID를 기준으로 연결하고 MLflow ID가 있으면 함께 대조한다."""
    kind = record["kind"]
    if kind == "compare":
        for side in ("a", "b"):
            source = record["source_models"][f"run_{side}"]
            yield (source["evaluation_run_id"], source.get("evaluation_mlflow_run_id"),
                   ("eval",), side.upper())
    else:
        model = record.get("source_model") or {}
        source_id = model.get("run_id") or record.get("source_run_id")
        if source_id:
            yield source_id, record.get("train_mlflow_run_id"), ("train",), ""
        if record.get("source_prediction_run_id"):
            yield record["source_prediction_run_id"], None, ("infer", "eval"), "예측"


def _label(record):
    pair = record.get("source_models") or {}
    model = record.get("model_id") or record.get("model")
    if pair:
        model = " → ".join(pair[k]["model_id"] for k in ("run_a", "run_b"))
    dataset = record.get("dataset") or "—"
    if isinstance(dataset, dict):
        dataset = dataset["name"]
    title = f"{TITLES[record['kind']]} · {model} · {dataset} · {record['run_name']}"
    return re.sub(r"[\[\]<>\r\n]", " ", title)


def _relations(records):
    links = defaultdict(list)
    for uid, record in records.items():
        for parent, mid, kinds, role in _sources(record):
            source = records.get(parent)
            if source is None:
                continue  # 로컬 전용 실행이나 다른 저장소의 실행
            if (parent == uid or source["kind"] not in kinds
                    or (mid and source["mlflow"]["run_id"] != mid)):
                raise ValueError(f"출처가 다른 실행입니다: {uid} → {parent}")
            arrow = f" ({role})" if role else ""
            links[uid].append((parent, f"입력{arrow}"))
            links[parent].append((uid, f"후속{arrow}"))
    return links


def _files(folder, record, options, include_raw):
    """명시한 결과만 공개한다. 기존 체크포인트 업로드 선택은 학습 로거에 맡긴다."""
    if options.get("kind") == "none" or not options.get("log_artifacts", True):
        return
    names = ["log.txt", "run.json", *RESULTS[record["kind"]]]
    names.extend(sorted(p.name for p in folder.glob("log-rank[0-9][0-9][0-9].txt")))
    if options.get("log_config", True):
        if record["kind"] == "train":
            names.append("train_config.initial.yaml")
        elif record["kind"] in ("compare", "infer"):
            names.append(".hydra/config.yaml")
    if record["kind"] == "eval" and (include_raw or options.get("log_predictions")):
        names.extend(("predictions.json", "matches.jsonl"))
    for name in names:
        path = folder / name
        if not path.is_file():
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"외부 파일 업로드 거부: {path}")
        digest = record.get(f"{path.stem}_sha256")
        if digest and sha256_file(path, len(digest)) != digest:
            raise ValueError(f"결과 해시 불일치: {path}")
        yield path


def _description(old, record, home, files, related, *, log_artifacts):
    # 연구자가 입력한 본문과 무효 사유는 자동 구간 밖에 그대로 둔다.
    review = existing_menu(old)
    if old.startswith(HEADER):
        _, sep, old = old.partition(SEPARATOR)
        if not sep:
            raise ValueError("자동 링크와 사용자 메모의 경계를 확인하세요.")
    elif old:
        old = "\n\n" + old
    route = _route(record)
    menu = [f"[전체 실행]({home})"]
    for name, title in (
        ("log.txt", "실행 로그"), ("summary.json", "학습 요약"), ("progress.json", "에폭 기록"),
        ("metrics.json", "지표"), ("per_image.csv", "이미지별 결과"),
        ("comparison.csv", "이미지별 변화"), ("slices_delta.csv", "조건별 변화"),
        ("run.json", "실행 정보"),
    ):
        if name in files:
            menu.append(f"[{title}]({route}/artifactPath/{name})")
    menu.append(f"[결과물]({route}/artifacts)")
    head = HEADER
    if review and record["kind"] in ("eval", "compare"):
        head += review + "\n\n"
    head += " · ".join(menu)
    body = "\n".join(f"- {role} [{_label(r)}]({_route(r)})" for role, r in related)
    note = head + ("\n\n" + body if body else "") + SEPARATOR + old
    if len(note) <= 8000:
        return note, None
    # MLflow의 태그 길이를 넘는 긴 계보는 Markdown 아티팩트로 둔다.
    if log_artifacts and body:
        note = head + f" · [연관 실행]({route}/artifactPath/related.md)" + SEPARATOR + old
        if len(note) <= 8000:
            return note, body
    logger.warning("기존 설명을 보존하기 위해 연관 링크를 생략합니다: %s", record["run_name"])
    note = head + SEPARATOR + old
    return (note if len(note) <= 8000 else old.removeprefix("\n\n")), None


def _records(root):
    entries = []
    for path in sorted(root.glob("*/run.json")):
        if path.parent.is_symlink():
            continue
        if path.is_symlink() and (
            root.resolve() != run_archive.ROOT.resolve()
            or not path.resolve().is_relative_to(run_archive.STORE.resolve())
        ):
            continue
        record = read_json(path)
        tracking = record.get("mlflow") or {}
        if path.is_symlink():
            eid, mid = tracking["experiment_id"], tracking["run_id"]
            expected = run_archive.location(
                run_archive.STORE, eid, mid, f"mlflow-artifacts:/{eid}/{mid}/artifacts"
            )
            if path.resolve() != expected.absolute() / "run.json":
                raise ValueError(f"잘못된 MLflow 실행 링크: {path}")
        if (record.get("schema_version") != 2 or record.get("kind") not in RESULTS
                or record.get("status") not in ("completed", "failed", "cancelled")
                or not tracking.get("run_id") or not tracking.get("experiment_id")):
            continue
        if not record.get("run_id") or path.parent.name != record["run_name"]:
            raise ValueError(f"실행 ID 또는 경로 오류: {path}")
        entries.append(record)
    for keys in ([r["run_id"] for r in entries], [r["mlflow"]["run_id"] for r in entries]):
        if any(n > 1 for n in Counter(keys).values()):
            raise ValueError("중복 실행 ID가 있어 MLflow 연결을 중단합니다.")
    return {r["run_id"]: r for r in entries}


def _checked_run(client, record):
    tracking = record["mlflow"]
    run = client.get_run(tracking["run_id"])
    tags = run.data.tags
    if (run.info.lifecycle_stage != "active"
            or run.info.experiment_id != str(tracking["experiment_id"])
            or (tags.get("local.run_id") or tags.get("run_id")) != record["run_id"]
            or tags.get("kind") != record["kind"]):
        raise ValueError(f"MLflow 실행 정보 불일치: {record['run_name']}")
    return run


def _sync_workspace_tags(client, run, folder, *, apply):
    """기존 이관 경로와 정확히 일치하는 태그만 갱신한다. 원본 기록은 유지한다."""
    old = f"outputs/runs/detect/{folder.name}"
    current = (run_archive.ROOT / folder.name).as_posix()
    keys = [key for key in ("local.run_dir", "run_dir") if run.data.tags.get(key) == old]
    if apply:
        for key in keys:
            client.set_tag(run.info.run_id, key, current)
    return len(keys)


def _options(folder):
    path = folder / ".hydra/config.yaml"
    if not path.is_file():
        logger.warning("기록 설정이 없어 아티팩트 업로드를 생략합니다: %s", folder)
        return {"log_artifacts": False}
    return (read_yaml(path) or {}).get("tracking") or {}


def _refresh(record, path):
    # 재개 시 기존 Run에 누적된 로그와 이후 상태를 반영한다.
    if record["kind"] != "train" or not record.get("resumes"):
        return False
    return path.name != "train_config.initial.yaml"


def publish(root, uri, *, apply=False, include_raw=False, current=None, options=None):
    """기존 Run만 보완한다. 자동 호출은 이번 실행과 인접한 실행의 설명을 갱신한다."""
    client = MlflowClient(tracking_uri=uri)
    # 동시에 끝난 두 평가가 동일한 학습 설명을 바꿀 때 마지막 갱신에 둘 다 포함한다.
    fd = os.open(root.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        records = _records(root)
        if not records or (current and current not in records):
            raise ValueError(f"연결할 MLflow 실행이 없습니다: {root}")
        links = _relations(records)
        groups = Counter(str(r["mlflow"]["experiment_id"]) for r in records.values())
        home = experiments_route(groups)
        targets = set(records)
        if current and groups[str(records[current]["mlflow"]["experiment_id"])] > 1:
            targets = {current, *(uid for uid, _ in links[current])}
        remote = {}
        for uid in sorted(targets):
            try:
                remote[uid] = _checked_run(client, records[uid])
            except Exception:
                if not current or current == uid:
                    raise
                logger.warning("연결할 수 없는 MLflow 실행 제외: %s", uid, exc_info=True)
        counts = Counter(runs=len(remote))
        for uid, run in remote.items():
            record = records[uid]
            folder = root / record["run_name"]
            mid = run.info.run_id
            available = {f.path for f in client.list_artifacts(mid) if not f.is_dir}
            cfg = options if uid == current and options is not None else _options(folder)
            managed = run_archive.managed(folder, uri)
            upload = not current or uid == current
            if managed and upload and cfg.get("log_artifacts", True) and cfg.get("kind") != "none":
                with nullcontext() if current else rundir.lock(folder):
                    count, files = run_archive.archive(
                        client, run, folder, apply=apply, options=cfg, include_raw=include_raw,
                    )
                if count:
                    counts["files"] += count
                available.update(files)
                if changed := _sync_workspace_tags(client, run, folder, apply=apply):
                    counts["paths"] += changed
            elif upload:
                for path in _files(folder, record, cfg, include_raw):
                    if path.name in available and not (current and _refresh(record, path)):
                        continue
                    if apply:
                        client.log_artifact(mid, str(path))
                    available.add(path.name)
                    counts["files"] += 1
            old = run.data.tags.get(NOTE, "")
            related = [(role, records[key]) for key, role in links[uid]
                       if key not in targets or key in remote]
            note, overflow = _description(
                old, record, home, available, related, log_artifacts=cfg.get("log_artifacts", True)
            )
            if overflow:
                previous = None
                if "related.md" in available:
                    if not old.startswith(HEADER) or "/artifactPath/related.md" not in old:
                        raise ValueError(f"기존 아티팩트 이름과 충돌합니다: {mid}/related.md")
                    previous = Path(client.download_artifacts(mid, "related.md")).read_text()
                if overflow != previous:
                    if apply:
                        client.log_text(mid, overflow, "related.md")
                    counts["files"] += 1
            if old != note:
                if apply:
                    client.set_tag(mid, NOTE, note)
                counts["notes"] += 1
        if apply and uri == run_archive.URI and root.resolve() == run_archive.ROOT.resolve():
            # run.json 저장 시점에는 아직 게시 전이다. 링크가 생긴 뒤 UI 정보를 반영한다.
            from tracking.run_index import refresh_index

            refresh_index(root)
        return home, counts
    finally:
        os.close(fd)


def _record_early_failure(run_dir, uri):
    """학습기 시작 전이나 평가용 추론 도중 실패해 아직 Run이 없는 경우를 기록한다."""
    record = rundir.read_record(run_dir)
    kind = record["kind"]
    if uri.startswith(("http://", "https://")):
        common.check_server(uri)
    eid = common.ensure_experiment(uri, record["experiment_name"], kind=kind)
    client = MlflowClient(tracking_uri=uri)
    if kind == "compare":
        pair = record["source_models"]
        model = pair["run_a"]["model_id"]
        other = pair["run_b"]["model_id"]
    else:
        model = record.get("model_id") or f"{record['model']}.{record['run_id'][:8]}"
        other = None
    name = layout.mlflow_run_name(run_dir.name, model, other)
    cancelled = record["status"] == "cancelled"
    tags = {
        "task": record["task"], "kind": kind, "local.run_id": record["run_id"],
        "local.run_dir": record["run_dir"], "experiment.name": record["experiment_name"],
        "experiment.status": "interrupted" if cancelled else "failed",
    }
    run = client.create_run(
        eid, run_name=name, tags=tags,
        start_time=int(datetime.fromisoformat(record["created_at"]).timestamp() * 1000),
    )
    client.set_terminated(
        run.info.run_id, status="KILLED" if cancelled else "FAILED",
        end_time=int(datetime.fromisoformat(record["finished_at"]).timestamp() * 1000),
    )
    record.update(mlflow_run_id=run.info.run_id, mlflow_experiment_id=eid, mlflow_run_name=name)
    rundir.write_record(run_dir, record)
    return read_json(run_dir / "run.json")


def _finish(run_dir: Path, options: dict) -> None:
    record = read_json(run_dir / "run.json")
    if record.get("schema_version") != 2 or record.get("kind") not in RESULTS:
        return
    info = record.get("mlflow") or {}
    if (
        not info.get("run_id") and not record.get("resumes")
        and record["kind"] in {"train", "eval", "compare"}
        and record["status"] in {"failed", "cancelled"}
    ):
        record = _record_early_failure(run_dir, options["uri"])
        info = record["mlflow"]
    if not info.get("run_id") or not info.get("experiment_id"):
        return
    uri = options["uri"]
    home, _ = publish(run_dir.parent, uri, current=record["run_id"], options=options, apply=True)
    if uri.startswith(("http://", "https://")) and "@" not in uri:
        logger.info("MLflow 실행: %s", browser_url(uri, _route(record)))
        logger.info("전체 실행: %s", browser_url(uri, home))


@contextmanager
def on_finish(run_dir: Path, options: dict):
    """파일 로그를 닫은 뒤 게시한다. 전송 실패가 원래 실행 상태를 바꾸지 않는다."""
    try:
        yield
    finally:
        if options.get("kind") == "mlflow" and (run_dir / "run.json").is_file():
            try:
                _finish(run_dir, options)
            except Exception:
                logger.exception("MLflow 실행 파일·링크 갱신 실패: %s", run_dir)
