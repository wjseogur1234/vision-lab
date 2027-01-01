"""MLflow REST로 게시된 Run을 조회한다. 검수 컨테이너에도 같은 코드를 쓴다."""

import json
import re
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from tracking.review_links import NOTE, REVIEW_TAG, STATUS_TAG, existing_menu
from tracking.run_identity import REVIEW_SPLITS

if __package__:
    from . import run_archive
else:
    import run_archive


REVIEW_FILES = {
    "eval": {"predictions.json", "matches.jsonl", "metrics.json"},
    "compare": {"comparison.csv"},
}


def _pages(uri, key, **params):
    url = f"{uri.rstrip('/')}/api/2.0/mlflow/{key}/search"
    while True:
        if key == "experiments":
            request = Request(url + "?" + urlencode(params))
        else:
            request = Request(url, json.dumps(params).encode(), {"Content-Type": "application/json"})
        with urlopen(request, timeout=30) as response:
            data = json.load(response)
        yield from data.get(key, [])
        if not data.get("next_page_token"):
            return
        params["page_token"] = data["next_page_token"]


def _runs(uri, mid=None):
    experiments = {
        e["experiment_id"]: e.get("name") for e in _pages(uri, "experiments", max_results=100)
    }
    if not experiments:
        return
    expr = f"tags.`{run_archive.TAG}` != ''"
    if mid:
        if not re.fullmatch("[0-9a-f]{32}", mid):
            raise ValueError("잘못된 MLflow Run ID")
        expr += f" AND attributes.run_id = '{mid}'"
    for row in _pages(uri, "runs", experiment_ids=list(experiments), filter=expr, max_results=100):
        info = row["info"]
        tags = {item["key"]: item["value"] for item in row["data"]["tags"]}
        kind = tags.get("kind")
        if info["lifecycle_stage"] != "active" or info["status"] == "RUNNING":
            continue
        yield {**info, "experiment_name": experiments[info["experiment_id"]]}, tags, kind


def published(uri, store, *, review=False, mid=None):
    for info, tags, kind in _runs(uri, mid):
        if review and (kind not in REVIEW_FILES or info["status"] != "FINISHED"
                       or tags.get("experiment.status") == "invalid"):
            continue
        base = run_archive.location(
            store, info["experiment_id"], info["run_id"], info["artifact_uri"],
        )
        checksum = tags[run_archive.TAG]
        record, files = run_archive.read_manifest(base, checksum)
        if (record["run_id"] != (tags.get("local.run_id") or tags.get("run_id"))
                or record["kind"] != kind):
            raise ValueError(f"Run 정보 불일치: {base}")
        yield record, base, checksum, files, tags.get("experiment.status")


def listings(uri):
    """색인에 필요한 현재 표시 이름과 식별 정보만 한 번에 조회한다."""
    return {
        info["run_id"]: {
            "local_id": tags.get("local.run_id") or tags.get("run_id"),
            "kind": kind,
            "invalid": tags.get("experiment.status") == "invalid",
            "finished": info["status"] == "FINISHED",
            "title": info.get("run_name") or tags.get("mlflow.runName"),
            "experiment_id": info["experiment_id"],
            "experiment_name": info.get("experiment_name"),
            "artifact_uri": info["artifact_uri"],
            "manifest": tags[run_archive.TAG],
            "review_menu": (menu := existing_menu(tags.get(NOTE, ""))),
            "linked": "](" in menu,
            "review_selected": tags.get(REVIEW_TAG, "").strip().lower() == "true",
            "review_status": tags.get(STATUS_TAG),
        }
        for info, tags, kind in _runs(uri)
    }


def restore(root=run_archive.ROOT, uri=run_archive.URI, *, mid=None):
    """서버가 게시한 실행의 링크를 복원한다. 삭제한 파일과 로컬 작업을 구분한다."""
    result = []
    for record, base, checksum, _, status in published(uri, run_archive.STORE, mid=mid):
        if mid and status == "invalid":
            raise ValueError(f"무효 Run: {mid}")
        folder = root / record["run_name"]
        if not mid and (folder / "run.json").is_file() and not (folder / "run.json").is_symlink():
            continue  # 실행 중이거나 아직 게시되지 않은 로컬 작업
        result.append(run_archive.project(root, base, checksum))
    return result


def resolve(value, uri=run_archive.URI):
    """Hydra에서 경로와 runs:/<MLflow ID>를 모두 받는다."""
    if not str(value).startswith("runs:/"):
        path = Path(value)
        source = path / "run.json"
        if not source.is_symlink() or not run_archive.managed(path, uri):
            return path
        # URL과 작업 링크 모두 서버의 삭제·무효 상태를 따른다.
        record = json.loads(source.read_bytes())
        target = resolve("runs:/" + record["mlflow"]["run_id"], uri)
        if path.resolve() != target.resolve():
            raise ValueError(f"다른 실행을 가리키는 링크: {path}")
        return path
    mid = str(value).removeprefix("runs:/")
    if not re.fullmatch("[0-9a-f]{32}", mid):
        raise ValueError("runs:/ 뒤에 MLflow Run ID를 지정하세요.")
    folders = restore(uri=uri, mid=mid)
    if len(folders) != 1:
        raise ValueError(f"게시된 MLflow Run을 찾을 수 없습니다: {mid}")
    return folders[0]


def project_review_run(root, store, mid, item):
    """Link one published, complete evaluation or comparison in an isolated directory."""
    kind = item["kind"]
    if kind not in REVIEW_FILES or not item["finished"] or item["invalid"]:
        return None
    base = run_archive.location(store, item["experiment_id"], mid, item["artifact_uri"])
    checksum = item["manifest"]
    record, files = run_archive.read_manifest(base, checksum)
    if record["run_id"] != item["local_id"] or record["kind"] != kind:
        raise ValueError(f"Run 정보 불일치: {base}")
    if (record.get("split") not in REVIEW_SPLITS or record["status"] != "completed"
            or record.get("experiment_status") == "invalid"
            or not REVIEW_FILES[kind] <= files.keys()):
        return None
    names = {"run.json", *REVIEW_FILES[kind]}
    if kind == "eval":
        names.update(("qualitative/cases.csv", "per_image.csv"))
    # The large predictions and matches are checked while streaming review_rows().
    # Cases have no separate hash in older run.json files.
    for key in (names & files.keys()) - {"predictions.json", "matches.jsonl", "run.json"}:
        if run_archive.digest(base / key) != files[key]:
            raise ValueError(f"MLflow 검수 파일 해시 불일치: {base / key}")
    return run_archive.project(root, base, checksum, names=names, verify=False)


def project_review(root, uri, store):
    """검수 중에만 읽기 전용 MLflow 원본을 가리키는 링크를 만든다."""
    for mid, item in listings(uri).items():
        project_review_run(root, store, mid, item)
