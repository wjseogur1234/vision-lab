"""가공 데이터 계보와 실행 색인을 읽어 로컬 조회용 카탈로그를 만든다."""

import fcntl
import logging
import os
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from utils.dataset_paths import FOLDERS, PROCESSED, directory_for, profile_for
from utils.file_io import read_csv, read_yaml, write_csv

logger = logging.getLogger(__name__)
INDEX = Path("outputs/workspace/detect/experiments.csv")
REGISTRY = Path("data/registry/datasets.yaml")
SPLITS = ("train", "val", "test")


def _read(path):
    return (read_yaml(path) or {}) if path.is_file() else {}


def _cell(value):
    return escape(str(value or "—"), quote=False).replace("|", "&#124;").replace("\n", " ")


def _link(label, url):
    return f"[{_cell(label)}]({quote(str(url), safe=':/?#=&%')})" if url else _cell(label)


def _sources(row, meta):
    ids = row.get("source_ids") or [f"aihub:{key}" for key in meta.get("source_manifest", {})]
    return ", ".join(str(i).replace("aihub:", "AI Hub ") for i in ids)


def _group(row):
    if row["scope"] == "smoke":
        return "Smoke"
    return "혼합" if ", " in row["sources"] else row["sources"] or "기타"


def _inventory(repo):
    doc = _read(repo / REGISTRY)
    if doc and doc.get("schema_version") != 1:
        raise ValueError("지원하지 않는 레지스트리 버전")
    evidence = repo / REGISTRY.with_name("validation.csv")
    checked = {r["uid"]: r for r in read_csv(evidence)} if evidence.is_file() else {}
    registered = {(r["profile"], r["canonical_name"]): r for r in doc.get("releases", [])}
    held = {r["name"]: r for r in doc.get("holds", [])}
    rows, aliases = {}, {}
    for scope in FOLDERS:
        root = repo / PROCESSED / scope
        profile = profile_for(scope)
        names = {n for p, n in registered if p == profile}
        if profile == "full":
            names.update(held)
        if root.is_dir():
            names.update(p.name for p in root.iterdir() if not p.is_symlink() and p.is_dir()
                         and p.name != "metadata" and not p.name.startswith(".")
                         and not p.name.endswith(".tmp"))
        for name in sorted(names):
            if Path(name).name != name or name in ("", ".", ".."):
                raise ValueError(f"잘못된 데이터셋 이름 {name}")
            folder = root / name
            local = folder.is_dir() and not folder.is_symlink()
            meta = _read(folder / "metadata.yaml") if local else {}
            spec = _read(folder / "release.yaml") if local else {}
            item = registered.get((profile, name), held.get(name, {}) if profile == "full" else {})
            proof = checked.get(item.get("uid"))
            if proof and (proof["status"] != item["status"]
                          or proof["digest"] != item.get("dataset_digest")
                          or proof["release_key"] != item.get("release_key")):
                raise ValueError(f"등록 근거가 다른 데이터셋 {name}")
            key = f"{scope}/{name}"
            for ref in [name, *item.get("aliases", []), item.get("release_key"), item.get("uid")]:
                if ref and aliases.setdefault((scope, ref), key) != key:
                    raise ValueError(f"데이터셋 이름 중복 {ref}")
            counts = item.get("counts") or {
                k: v.get("images") for k, v in meta.get("summary", {}).items()
                if k in SPLITS and isinstance(v, dict)
            }
            parents = spec.get("parents") or []
            parent = (item.get("parent_ref") or (parents[0] if parents else None)
                      or meta.get("parent_dataset") or (meta.get("resized_from") or {}).get("name"))
            frames = meta.get("frames_folder")
            saved = item.get("fiftyone") or {}
            if profile == "full" and name in held and local:
                saved = {"name": name}
            url = os.getenv("FIFTYONE_PUBLIC_URL", "http://127.0.0.1:5151").rstrip("/")
            reason = item.get("reason") or item.get("change_reason")
            row = {
                "scope": scope, "name": name, "sources": _sources(item, meta) or _sources(spec, meta),
                "parent": parent, "frames": frames, "status": item.get("status", "unregistered"),
                "available": local, "path": str(PROCESSED / key),
                "uid": item.get("uid"), "release_key": item.get("release_key"),
                **{k: counts.get(k) for k in SPLITS}, "frame_count": item.get("frames"),
                "reason": reason, "validation": proof["decision"] if proof else "",
                "dvc_pointer": (str(PROCESSED / (key + ".dvc"))
                                if (root / (name + ".dvc")).is_file() else None),
                "fiftyone_url": url + "/datasets/" + quote(saved["name"], safe="") if saved else "",
            }
            rows[key] = row
    for row in rows.values():
        for field in ("parent", "frames"):
            ref = row[field]
            if ref:
                row[field] = aliases.get((row["scope"], ref), aliases.get(("raw", ref), ref))
    return rows, aliases


def _associate(repo, rows, aliases):
    # A matching display name cannot override a conflicting UID or release.
    index = repo / INDEX
    runs = read_csv(index) if index.is_file() else []
    grouped = defaultdict(list)
    for run in runs:
        scope = directory_for(run.get("dataset_profile") or "full")
        uid = run.get("dataset_uid")
        ref = run.get("dataset")
        key = aliases.get((scope, uid or ref))
        target = rows.get(key, {})
        status = run.get("input_status")
        if uid:
            if (status != "verified" or target.get("status") != "verified"
                    or target.get("uid") != uid or target.get("release_key") != run.get("release_key")
                    or aliases.get((scope, ref)) != key):
                key = None
        elif status != "conflict" or target.get("status") != "conflict":
            key = None
        run["catalog_path"] = rows[key]["path"] if key else ""
        grouped[key].append(run)
    for key, row in rows.items():
        counts = Counter(r["kind"] for r in grouped[key])
        row.update({kind + "_runs": counts[kind] for kind in ("train", "eval", "compare")})
    return runs, grouped


STATUS = {"verified": "등록", "conflict": "등록 보류", "unregistered": "미등록"}
KIND = {"train": "학습", "eval": "평가", "compare": "비교"}


def _render(repo, rows, runs, grouped):
    present = Counter(row["scope"] for row in rows.values() if row["available"])
    ids = {key: f"d{i}" for i, key in enumerate(rows, 1)}
    counts = Counter(run["kind"] for run in runs)
    top = [
        "# 데이터셋 카탈로그", "",
        (f"**전체 가공본 {present['raw']}개 · Smoke {present['smoke']}개**　"
         f"학습 {counts['train']}건 · 평가 {counts['eval']}건 · 비교 {counts['compare']}건"),
        "",
        ("[계보와 변경 근거](lineage.md) · [전체 목록](datasets.csv) · "
         "[이전 이름](aliases.csv) · [실험 CSV](experiments.csv)"),
        "",
        "폴더명을 누르면 데이터를 엽니다. 실행 수를 누르면 해당 모델과 MLflow 링크로 이동합니다.",
        "등록 보류는 분할 검증을 통과하지 못한 기존 입력입니다. 별칭과 metadata는 개수에서 제외합니다.",
        "실행 수는 모든 상태를 포함합니다. 시각은 로컬 기록, 모델명은 MLflow Run을 엽니다.",
        "",
    ]
    if (repo / "outputs/reports/lineage.md").is_file():
        top += ["[학습 → 평가 → 비교 전체 연결](../../../outputs/reports/lineage.md)", ""]
    graph = ["# 데이터셋 계보", "", "[카탈로그로 돌아가기](README.md)", "",
             "실선은 파생 관계, 점선은 원천 또는 프레임 입력입니다.", "",
             "```mermaid", "flowchart LR"]
    details = ["", "| 데이터셋 | 부모 또는 원천 | 변경 사항 및 보류 사유 |",
               "|---|---|---|"]
    groups = defaultdict(list)
    origins = {}
    for key, row in rows.items():
        groups[_group(row)].append(key)
        ident = ids[key]
        title = row["name"].replace('"', "").replace("<", "").replace(">", "")
        graph.append(f'    {ident}["{title}"]')
        parent = row["parent"]
        if parent in ids:
            graph.append(f'    {ids[parent]} --> {ident}')
        else:
            for origin in (parent or row["sources"] or "미확인").split(", "):
                source = origin.replace('"', "").replace("<", "").replace(">", "")
                graph.append(f'    s{origins.setdefault(source, len(origins))}["{source}"] -.-> {ident}')
            if row["frames"] in ids:
                graph.append(f'    {ids[row["frames"]]} -.-> {ident}')
        if row["status"] == "conflict":
            graph.append(f"    style {ident} fill:#ffe0b2,color:#422900")
        reason = row["reason"] or "—"
        details.append(f"| {_cell(key)} | {_cell(parent or row['sources'])} | {_cell(reason)} |")
    if groups:
        top.extend(["```mermaid", "flowchart LR"])
        for i, (group, keys) in enumerate(sorted(groups.items())):
            total = sum(len(grouped[key]) for key in keys)
            label = escape(group).replace("\n", " ")
            top.append(f'    data["가공 데이터"] --> g{i}["{label} · {len(keys)}개"]')
            if total:
                top.append(f'    g{i} --> runs{i}["관련 실행 {total}건"]')
        top.extend(["```", ""])
    for group, keys in sorted(groups.items()):
        top.extend([f"## {group} · {len(keys)}개", "",
                    "| 데이터셋 | 부모 또는 원천 | Train / Val / Test | 상태 | 관련 실행 | 검수 |",
                    "|---|---|---:|---|---|---|"])
        for key in keys:
            row = rows[key]
            title = _link(row["name"], "../" + key if row["available"] else "")
            parent = row["parent"] or row["sources"]
            if parent in rows:
                parent = rows[parent]["name"]
            sizes = " / ".join(f"{row[s]:,}" if row[s] is not None else "–" for s in SPLITS)
            if row["frame_count"]:
                sizes = f"프레임 {row['frame_count']:,}장"
            status = STATUS.get(row["status"], row["status"])
            if not row["available"]:
                status += " · 로컬 없음"
            n = Counter(r["kind"] for r in grouped[key])
            order = [*KIND, *sorted(n.keys() - KIND.keys())]
            label = " · ".join(f"{KIND.get(k, k)} {n[k]}" for k in order if n[k])
            anchor = "#" + key.replace("/", "-").lower()
            link = _link(label, anchor) if label else "—"
            review = _link("FiftyOne", row["fiftyone_url"]) if row["fiftyone_url"] else "—"
            top.append(f"| {title} | {_cell(parent)} | {sizes} | {status} | {link} | {review} |")
        top.append("")
    if grouped[None]:
        top.extend([f"미확인 실행 {len(grouped[None])}건은 아래에 별도로 표시합니다.", ""])
    if not runs:
        top.extend(["실험 색인에 실행이 없습니다.", ""])
    for key in [*rows, None]:
        if not grouped[key]:
            continue
        title = key.replace("/", "-") if key else "연결 미확인"
        top.extend([f"## {title}", "",
                    "| 종류 | 모델 · MLflow | 실행 시각 | 분할 | 상태 | FiftyOne 검색어 |",
                    "|---|---|---|---|---|---|"])
        for run in reversed(grouped[key]):
            label = (run.get("mlflow_run_name") or "").removeprefix(run["run_name"] + " ")
            model = _link(label or run["model"], run.get("mlflow_url"))
            stamp = _link(run["run_name"], "../../../" + str(INDEX.parent / run["record"]))
            kind = KIND.get(run["kind"], run["kind"])
            top.append(f"| {kind} | {model} | {stamp} | {_cell(run['splits'])} | "
                       f"{_cell(run['status'])} | {_cell(run.get('fiftyone_search'))} |")
        top.append("")
    top.extend(["자동 생성 파일입니다. 직접 수정한 내용은 재생성 시 사라집니다.",
                "수동 갱신은 프로젝트 루트에서 `docker compose run --rm lab python -m data.catalog`을 실행합니다.", ""])
    return "\n".join(top), "\n".join(graph + ["```", "", *details, ""])


def generate(repo=Path(".")):
    """Serialize concurrent publishers and replace only fully rendered files."""
    out = repo / PROCESSED / "catalog"
    if out.is_symlink():
        raise ValueError("카탈로그 폴더는 심볼릭 링크일 수 없습니다.")
    out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        rows, aliases = _inventory(repo)
        runs, grouped = _associate(repo, rows, aliases)
        overview, lineage = _render(repo, rows, runs, grouped)
        names = [{"scope": scope, "alias": ref, "name": rows[key]["name"],
                  "path": rows[key]["path"]} for (scope, ref), key in sorted(aliases.items())
                 if ref not in (rows[key]["name"], rows[key]["uid"], rows[key]["release_key"])]
        with TemporaryDirectory(dir=out) as tmp:
            stage = Path(tmp)
            write_csv(stage / "datasets.csv", list(next(iter(rows.values()), {"scope": "", "name": ""})),
                      rows.values())
            write_csv(stage / "aliases.csv", ["scope", "alias", "name", "path"], names)
            write_csv(stage / "experiments.csv", list(runs[0]) if runs else
                      ["catalog_path", "run_id", "kind", "mlflow_url"], runs)
            (stage / "lineage.md").write_text(lineage, encoding="utf-8")
            (stage / "README.md").write_text(overview, encoding="utf-8")
            for path in sorted(stage.iterdir(), key=lambda p: p.name == "README.md"):
                target = out / path.name
                if not target.is_symlink() and target.is_file() and target.read_bytes() == path.read_bytes():
                    continue
                path.replace(target)
    finally:
        os.close(fd)
    return out / "README.md"


def refresh_for(path):
    """A catalog failure must not invalidate an already published dataset or Run."""
    try:
        repo = Path.cwd()
        destinations = {repo / PROCESSED / scope for scope in FOLDERS}
        if path.resolve().parent in destinations or path.resolve() == repo / INDEX:
            generate(repo)
    except Exception:
        logger.exception("데이터셋 카탈로그 갱신 실패")
