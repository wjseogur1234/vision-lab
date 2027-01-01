"""가공 데이터 계보와 실행 색인을 읽어 로컬 조회용 카탈로그를 만든다."""

import fcntl
import logging
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from utils.catalog_markdown import render
from utils.dataset_paths import FOLDERS, PROCESSED, SPLITS, directory_for, profile_for
from utils.file_io import read_csv, read_json, read_yaml, write_csv, write_json

logger = logging.getLogger(__name__)
INDEX = Path("outputs/workspace/detect/experiments.csv")
REGISTRY = Path("data/registry/datasets.yaml")


def _read(path):
    return (read_yaml(path) or {}) if path.is_file() else {}


def _sources(row, meta):
    ids = row.get("source_ids") or [f"aihub:{key}" for key in meta.get("source_manifest", {})]
    return ", ".join(str(i).replace("aihub:", "AI Hub ") for i in ids)


def _image_root(repo, folder, meta):
    # 101은 외부 원본을 공유한다. 다른 가공본의 이전 image_root 대신 현행 링크를 따른다.
    if meta.get("image_root") == "data/raw":
        return "data/raw"
    images = folder / "images"
    if not images.is_dir():
        return ""
    target = images.resolve()
    base = repo.resolve()
    return str(target.relative_to(base)) if target.is_relative_to(base) else ""


def _review(item, folder, local, metadata, validation, mode):
    if validation is None:
        if local and item.get("status") == "conflict" and item.get("name"):
            return {"name": item["name"]}
        return item.get("fiftyone") or {}
    saved = validation.get(item.get("uid"))
    digest = item.get("split_digests", {}).get("val")
    if (not saved or not local or item.get("profile") != "full" or item.get("status") != "verified"
            or not digest or saved["split_digest"] != digest
            or saved["images"] != item.get("counts", {}).get("val")
            or not (folder / "annotations/val.json").is_file()):
        return {}
    if not metadata:
        if mode != "val":
            return {}
        coco = read_json(folder / "annotations/val.json")
        val = {"images": len(coco["images"]), "objects": len(coco["annotations"])}
    else:
        val = read_json(metadata / "build.json")["counts"]["by_split"]["val"]
    return saved if all(saved[k] == val[k] for k in ("images", "objects")) else {}


def _inventory(repo, validation, mode):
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
            metadata = root / "metadata" / name
            tables = ("build.json", "images.csv", "objects.csv")
            if not local or not all((metadata / table).is_file() for table in tables):
                metadata = None
            saved = _review(item, folder, local, metadata, validation, mode)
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
                "image_root": _image_root(repo, folder, meta) if local else "",
                "metadata_path": str(metadata.relative_to(repo)) if metadata else "",
                "fiftyone_name": saved.get("name", ""),
                "fiftyone_split": "val" if saved and validation is not None else "",
                "fiftyone_objects": saved.get("objects"),
                "fiftyone_url": url + "/datasets/" + quote(saved["name"], safe="") if saved else "",
            }
            rows[key] = row
    for row in rows.values():
        for field in ("parent", "frames"):
            ref = row[field]
            if ref:
                row[field] = aliases.get((row["scope"], ref), aliases.get(("raw", ref), ref))
    return rows, aliases


def _associate(repo, rows, aliases, entries, mode):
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
        if entries is not None and "fiftyone_search" in run:
            # A stale name from the experiment index cannot identify a current saved view.
            views = {}
            if mode == "val" and key and target["fiftyone_split"]:
                views = entries[uid].get("views", {})
            run["fiftyone_search"] = views.get(run.get("run_id"), "")
        grouped[key].append(run)
    for key, row in rows.items():
        counts = Counter(r["kind"] for r in grouped[key])
        row.update({kind + "_runs": counts[kind] for kind in ("train", "eval", "compare")})
    return runs, grouped


def _validation_index(path, entries):
    if path is None:
        if entries is not None:
            raise ValueError("수동 검수 또는 val 자동 검수 모드에서만 등록 목록을 저장할 수 있습니다")
        return None
    if entries is None:
        entries = read_json(path) if path.is_file() else {}
    names = set()
    if not isinstance(entries, dict):
        raise TypeError("FiftyOne 등록 목록 형식이 잘못되었습니다")
    for uid, item in entries.items():
        if (not uid or not isinstance(item, dict) or not isinstance(item.get("name"), str)
                or not re.fullmatch(r"[a-zA-Z0-9_-]+", item["name"])
                or item["name"] in names or not item.get("split_digest")
                or not all(isinstance(item.get(k), int) and item[k] >= 0
                           for k in ("images", "objects"))):
            raise ValueError(f"FiftyOne val 등록 정보 오류 {uid}")
        names.add(item["name"])
    return entries


def generate(repo=Path("."), *, validation=None):
    """Serialize concurrent publishers and replace only fully rendered files."""
    out = repo / PROCESSED / "catalog"
    if out.is_symlink():
        raise ValueError("카탈로그 폴더는 심볼릭 링크일 수 없습니다.")
    out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        mode = os.getenv("FIFTYONE_CATALOG_MODE")
        dest = None
        if mode in {"manual", "val"}:
            dest = repo / "outputs/fiftyone" / mode / "validation.json"
        entries = _validation_index(dest, validation)
        rows, aliases = _inventory(repo, entries, mode)
        runs, grouped = _associate(repo, rows, aliases, entries, mode)
        overview, lineage = render(
            rows, runs, grouped, mode=mode, index_dir=INDEX.parent,
            has_lineage=(repo / "outputs/reports/lineage.md").is_file(),
        )
        if validation is not None:
            linked = {r["uid"] for r in rows.values() if r["fiftyone_split"]}
            if linked != set(entries):
                raise ValueError("FiftyOne과 레지스트리의 검증본이 다릅니다")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=dest.parent) as tmp:
                snapshot = Path(tmp) / dest.name
                write_json(snapshot, entries)
                snapshot.replace(dest)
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
