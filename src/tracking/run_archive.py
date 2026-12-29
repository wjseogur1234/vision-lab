"""Compose MLflow의 Run별 원본과 재생성 가능한 작업 경로를 연결한다."""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from tracking.run_identity import valid_stamp

TAG = "vision.manifest_sha256"
MANIFEST = "vision-manifest.json"
ROOT = Path("outputs/workspace/detect")
STORE = Path("outputs/mlflow/artifacts")
URI = "http://mlflow:5000"

# 기존 MLflow 화면의 파일 주소를 보존한다. 사용자 파일과 가중치는 수집하지 않는다.
FILES = {
    name: name for name in (
        "log.txt", "run.json", "train_config.initial.yaml", "train_config.yaml",
        "progress.json", "summary.json", "status.json", "metrics.json", "predictions.json",
        "matches.jsonl", "per_image.csv", "slices.csv", "comparison.csv", "slices_delta.csv",
        "qualitative/cases.csv", "results.csv", "metrics.jsonl", "profiling/resources.jsonl",
    )
}
FILES["profiling/latency.json"] = "latency.json"
for _name in ("config.yaml", "overrides.yaml", "config_diff.json", "config.pre-grouping.yaml",
              "validation.yaml"):
    FILES[f".hydra/{_name}"] = _name
for _name in (
    "confusion_matrix.csv", "curves/pr.csv", "curves/f1_conf.csv", "curves/iou_sweep.csv",
    "figures/confusion_matrix.png", "figures/f1_conf_curve.png", "figures/pr_curve.png",
    "figures/iou_sweep.png", "figures/loss_curve.png", "figures/val_ap_curve.png",
):
    FILES[f"artifacts/{_name}"] = _name


def managed(folder, uri):
    return folder.parent.resolve() == ROOT.resolve() and uri == URI


def artifact_name(name):
    if re.fullmatch(r"log-rank[0-9]{3}\.txt", name):
        return name
    if name not in FILES:
        raise ValueError(f"관리 대상이 아닌 파일: {name}")
    return FILES[name]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def location(store, eid, mid, uri):
    """서버가 반환한 경로가 이 Compose 저장소의 해당 Run인지 확인한다."""
    if not re.fullmatch(r"[0-9]+", str(eid)) or not re.fullmatch(r"[0-9a-f]{32}", mid):
        raise ValueError("MLflow ID 형식 오류")
    suffix = f"{eid}/{mid}/artifacts"
    folder = store / suffix
    if uri != f"mlflow-artifacts:/{suffix}" or folder.resolve() != store.resolve() / suffix:
        raise ValueError(f"MLflow 저장소 경로 불일치: {uri}")
    return folder


def _file(base, name):
    path = base / name
    if path.parent.resolve() != base.resolve() / Path(name).parent:
        raise ValueError(f"외부 경로 거부: {path}")
    return path


def _source(base, name):
    source = _file(base, artifact_name(name))
    if source.is_symlink():
        raise ValueError(f"아티팩트 링크 거부: {source}")
    return source


def _link(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        link = Path(temp) / "link"
        link.symlink_to(os.path.relpath(source, path.parent))
        link.replace(path)


def read_manifest(base, checksum):
    path = base / MANIFEST
    if path.is_symlink() or digest(path) != checksum:
        raise ValueError(f"MLflow 파일 목록 해시 불일치: {base}")
    files = json.loads(path.read_bytes())
    for name in files:
        _source(base, name)
    if digest(base / "run.json") != files["run.json"]:
        raise ValueError(f"MLflow 실행 기록 해시 불일치: {base}")
    record = json.loads((base / "run.json").read_bytes())
    mid = record["mlflow"]["run_id"]
    if (mid != base.parent.name or str(record["mlflow"]["experiment_id"]) != base.parents[1].name
            or not valid_stamp(record["run_name"])):
        raise ValueError(f"MLflow 실행 정보 불일치: {base}")
    return record, files


def project(root, base, checksum, *, names=None, verify=True):
    """MLflow 원본을 가리키는 상대 링크만 복원한다. 미전송 작업은 덮어쓰지 않는다."""
    record, files = read_manifest(base, checksum)
    folder = root / record["run_name"]
    if folder.is_symlink():
        raise ValueError(f"잘못된 실행 경로: {folder}")
    links = []
    for name, sha in files.items():
        if names is not None and name not in names:
            continue
        source = _source(base, name)
        target = _file(folder, name)
        if not source.is_file() or (verify and digest(source) != sha):
            raise ValueError(f"MLflow 아티팩트 손상: {source}")
        if target.is_symlink() and target.resolve() == source.resolve():
            continue
        if target.exists() or target.is_symlink():
            raise ValueError(f"동기화되지 않은 작업 파일: {target}")
        links.append((target, source))
    for target, source in links:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(os.path.relpath(source, target.parent))
    return folder


def archive(client, run, folder, *, apply, options, include_raw=False, store=STORE):
    """파일을 전송하고 전체 검증에 성공한 뒤에만 중복 파일을 링크로 교체한다."""
    mid = run.info.run_id
    base = location(store, run.info.experiment_id, mid, run.info.artifact_uri)
    if (base / MANIFEST).is_symlink():
        raise ValueError("파일 목록 경로를 확인하세요.")
    previous = run.data.tags.get(TAG)
    existing = digest(base / MANIFEST) if (base / MANIFEST).is_file() else None
    old = json.loads((base / MANIFEST).read_bytes()) if existing else {}
    record = json.loads((folder / "run.json").read_bytes())
    if (record["mlflow"]["run_id"] != mid or record["run_name"] != folder.name
            or str(record["mlflow"]["experiment_id"]) != str(run.info.experiment_id)):
        raise ValueError(f"MLflow 실행 정보 불일치: {folder}")
    names = [*FILES, *(p.name for p in folder.glob("log-rank[0-9][0-9][0-9].txt"))]
    files, pending = {}, []
    for name in names:
        path = _file(folder, name)
        if not path.exists() and not path.is_symlink():
            continue
        if (name.startswith(".hydra/") or name == "train_config.initial.yaml") and not (
            options.get("log_config", True) or name in old
        ):
            continue
        if (record["kind"] == "eval" and name in ("predictions.json", "matches.jsonl")
                and not include_raw and not options.get("log_predictions", True) and name not in old):
            continue
        source = _source(base, name)
        if path.is_symlink() and path.resolve() != source.resolve():
            raise ValueError(f"외부 링크 거부: {path}")
        sha = files[name] = digest(path)
        expected = record.get(f"{path.stem}_sha256")
        if expected and not sha.startswith(expected):
            raise ValueError(f"기록과 파일의 해시 불일치: {path}")
        if path.is_symlink():
            if old.get(name) != sha:
                raise ValueError(f"MLflow 아티팩트 해시 불일치: {path}")
            continue
        if source.is_file():
            saved = digest(source)
            if sha == saved:
                continue
            # 재개 시에만 기존 학습의 파일 갱신을 허용한다.
            if not (record["kind"] == "train" and record.get("resumes")
                    and saved == old.get(name)):
                raise ValueError(f"다른 MLflow 원본을 보호합니다: {source}")
        pending.append(name)
    # 목록 전송 직후 태그 기록이 실패한 경우에만 같은 목록을 다시 승인한다.
    if existing != previous and (old != files or pending or (folder / "run.json").is_symlink()):
        raise ValueError(f"기존 MLflow 파일 목록 해시 불일치: {mid}")
    if missing := old.keys() - files.keys():
        raise ValueError(f"이전 실행 파일이 없습니다: {sorted(missing)}")
    if not apply:
        return len(pending), files
    for name in pending:
        parent = Path(artifact_name(name)).parent
        client.log_artifact(mid, str(folder / name), None if parent == Path(".") else str(parent))
        if digest(_source(base, name)) != files[name]:
            raise ValueError(f"MLflow 업로드 해시 불일치: {name}")
    if old != files:
        client.log_dict(mid, files, MANIFEST)
    checksum = digest(base / MANIFEST)
    saved_record, saved_files = read_manifest(base, checksum)
    if saved_files != files or saved_record != record:
        raise ValueError(f"MLflow 기록 대조 실패: {mid}")
    if run.data.tags.get(TAG) != checksum:
        client.set_tag(mid, TAG, checksum)
    for name, sha in files.items():
        path = folder / name
        if not path.is_symlink():
            if digest(path) != sha:
                raise ValueError(f"전송 중 파일 변경: {path}")
            _link(path, _source(base, name))
    return len(pending), files


def checkout(folder, store=STORE):
    """학습을 재개하기 직전에만 쓰기 가능한 독립 파일을 만든다."""
    path = folder / "run.json"
    if not path.is_symlink():
        return
    record = json.loads(path.read_bytes())
    info = record["mlflow"]
    eid, mid = info["experiment_id"], info["run_id"]
    base = location(store, eid, mid, f"mlflow-artifacts:/{eid}/{mid}/artifacts")
    if path.resolve() != base.resolve() / "run.json" or (base / MANIFEST).is_symlink():
        raise ValueError(f"잘못된 학습 원본: {path}")
    files = json.loads((base / MANIFEST).read_bytes())
    with TemporaryDirectory(dir=folder) as temp:
        for name, sha in files.items():
            link = _file(folder, name)
            source = _source(base, name)
            if not link.is_symlink() or link.resolve() != source.resolve() or digest(source) != sha:
                raise ValueError(f"학습 재개 파일 불일치: {name}")
            copy = Path(temp) / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, copy)
        for name in sorted(files, key=lambda key: key == "run.json"):
            (Path(temp) / name).replace(folder / name)
