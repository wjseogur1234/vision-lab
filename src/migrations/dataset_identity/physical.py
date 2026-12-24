"""보존된 원본을 기준으로 한 건씩 옮긴다. 완료 증거가 없으면 다시 발급하지 않는다."""

import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

from src.migrations.dataset_identity.baseline.restore_checks import snapshot
from src.migrations.dataset_identity.batches import (
    BACKUP,
    BASE,
    HEAD,
    atomic_text,
    csv_text,
    dump,
    require,
)
from src.migrations.dataset_identity.plan import PLAN, STATE, git

from data.registry import REGISTRY, Registry
from tracking.provenance import dataset_hash_source
from utils.file_io import read_csv, read_json, read_yaml, sha256_file

IGNORE = Path(".dvcignore")
CACHE = Path("/app/.dvc/cache")
CONFIG = Path("configs/data")
INITIAL = STATE / "rename-plan.initial.csv"


def dvc(repo, *args):
    proc = subprocess.run(
        ["dvc", *args],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "DVC_NO_ANALYTICS": "true"},
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1000:])
    return proc.stdout


def new_store(folder):
    folder.mkdir(parents=True, exist_ok=False)
    dvc(folder, "init", "--no-scm")
    dvc(folder, "cache", "dir", "--local", str(CACHE))
    dvc(folder, "config", "cache.type", "copy")


def tree(path):
    return hashlib.sha256(json.dumps(snapshot(path), sort_keys=True).encode()).hexdigest()


def make_files(item, store):
    """기존 포인터와 설정은 원본 그대로 보관한다."""
    old = Path(item["path"])
    name = item["canonical_name"]
    new = old.with_name(name)
    files = {}
    if item["dvc_pointer"]:
        original = Path(item["dvc_pointer"])
        pointer = read_yaml(original)
        require(pointer["outs"][0]["path"] == old.name, "DVC 경로 오류")
        pointer["outs"][0]["path"] = name
        files[new.with_suffix(".dvc")] = dump(pointer)
    if item["identity"]["target"] == "frames":
        return files
    config = CONFIG / (old.name + ".yaml")
    target = CONFIG / (name + ".yaml")
    files[target] = config.read_text().replace(str(old), str(new))
    if config.with_suffix(".yaml.dvc").is_file():
        build = store / "config-build"
        new_store(build)
        (build / target.name).write_text(files[target])
        dvc(build, "add", "--no-relink", target.name)
        files[target.with_suffix(".yaml.dvc")] = (build / (target.name + ".dvc")).read_text()
    return files


def restore_check(row, store, baseline_tree):
    if not row["dvc_pointer"]:
        return "로컬 보존본과 전체 파일 일치"
    dest = store / "checkout"
    new_store(dest)
    pointers = [Path(row["dvc_pointer"])]
    config = CONFIG / (row["canonical_name"] + ".yaml.dvc")
    if config.exists():
        pointers.append(config)
    for pointer in pointers:
        (dest / pointer.parent).mkdir(parents=True, exist_ok=True)
        shutil.copy2(pointer, dest / pointer)
    dvc(dest, "checkout")
    require(json.loads(dvc(dest, "status", "--json")) == {}, "독립 DVC 복원 상태 오류")
    if config.exists():
        file = config.with_suffix("")
        require(sha256_file(dest / file) == sha256_file(file), "복원한 YAML 불일치")
    folder = dest / row["path"]
    for rel, target in row.get("links", {}).items():
        link = folder / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        # DVC에서 제외된 공유 이미지의 독립 복구본을 연결한다.
        relative = Path(os.path.normpath(link.parent / target)).relative_to(dest)
        source = BACKUP / "restore" / relative
        require(source.is_dir(), "링크 원본 복원 누락")
        mount = dest / relative
        if not mount.exists():
            mount.parent.mkdir(parents=True, exist_ok=True)
            mount.symlink_to(os.path.relpath(source, mount.parent), target_is_directory=True)
        link.symlink_to(target, target_is_directory=True)
        require(link.is_dir(), "복원한 공유 이미지 링크 단절")
    require(tree(folder) == baseline_tree, "복원한 파일 또는 링크 불일치")
    return "DVC checkout, status, 파일과 외부 링크 일치"


def marker(uid, old):
    return f"\n# {uid} 이전 경로와 포인터 보존\n/{old}.dvc\n/{old}/\n"


def registry_row(doc, uid):
    matches = [r for r in doc["releases"] if r["uid"] == uid]
    require(len(matches) == 1, "고유 UID가 아닙니다.")
    return matches[0]


def reference_check(before, folder, checked):
    reg = Registry.load()
    refs = [before["uid"], before["release_key"], before["canonical_name"], before["aliases"][0]]
    for ref in refs:
        selected = reg.resolve(ref)
        require(
            selected.folder.samefile(folder) and selected.row["uid"] == before["uid"],
            "입력 연결 불일치",
        )
    require(
        dataset_hash_source(folder) == (before["dataset_hash"], before["hash_source"]),
        "호환 해시 변경",
    )
    if before["identity"]["target"] == "person":
        for name in {folder.name, before["aliases"][0]}:
            cfg = read_yaml(CONFIG / (name + ".yaml"))
            require(Path(cfg["path"]).relative_to("/app").samefile(folder), "학습 YAML 경로 단절")
            for split in before["split_digests"]:
                media = Path(cfg[split]).relative_to("/app")
                require(
                    media.is_dir() and (folder / cfg["annotations"][split]).is_file(),
                    "학습 입력 단절",
                )
        require(
            read_yaml(folder / "metadata.yaml")["name"] == before["aliases"][0], "metadata 변경"
        )
    for rel in before.get("links", {}):
        require((folder / rel).is_dir(), "공유 링크 단절")
    fp = selected.verify(checked=checked)
    require(fp["fingerprints"] == before["fingerprints"], "구성별 지문 불일치")
    return fp["fingerprints"]


def save(path, doc):
    atomic_text(path, json.dumps(doc, ensure_ascii=False, indent=2) + "\n")


def rollback(store):
    """새 항목만 역순으로 회수한다. 예상과 다른 파일은 그대로 두고 중단한다."""
    journal = read_json(store / "journal.json")
    before = journal["before"]
    uid = before["uid"]
    old = Path(before["path"])
    new = old.with_name(before["canonical_name"])
    doc = read_yaml(REGISTRY)
    current = registry_row(doc, uid)
    if current != before:
        expected = journal["after"].copy()
        revision = current.get("pointer_commit")
        if revision and expected.get("dvc_pointer") and expected.get("pointer_commit") is None:
            require(git("merge-base", revision, "HEAD") == revision, "포인터 이력 확인 실패")
            pointer = expected["dvc_pointer"]
            raw = subprocess.check_output(["git", "show", f"{revision}:{pointer}"])
            require(hashlib.sha256(raw).hexdigest() == expected["pointer_sha256"], "포인터 변경")
            expected["pointer_commit"] = revision
        require(current == expected, "롤백 중 레지스트리 외부 변경 감지")
        current.clear()
        current.update(before)
        atomic_text(REGISTRY, dump(doc))
    meta = new.parent / "metadata" / new.name
    if journal["metadata"] and os.path.lexists(meta):
        require(meta.is_symlink() and str(meta.readlink()) == old.name, "메타데이터 링크 변경")
        meta.unlink()
    if new.exists():
        require(
            not new.is_symlink() and new.stat().st_ino == journal["inode"], "롤백 원본이 다릅니다."
        )
        if os.path.lexists(old):
            require(
                old.is_symlink() and old.readlink() == Path(new.name), "기존 경로가 사용 중입니다."
            )
            old.unlink()
        new.rename(old)
    for name, sha in reversed(list(journal["files"].items())):
        file = Path(name)
        if os.path.lexists(file):
            require(not file.is_symlink() and sha256_file(file) == sha, "추가 파일 외부 변경 감지")
            target = store / "withdrawn" / file
            target.parent.mkdir(parents=True, exist_ok=True)
            file.rename(target)
    segment = marker(uid, old)
    if segment in IGNORE.read_text():
        atomic_text(IGNORE, IGNORE.read_text().replace(segment, ""))
    require(
        old.stat().st_ino == journal["inode"] and tree(old) == journal["tree"],
        "복구 후 원본 불일치",
    )
    restored = reference_check(before, old, {})
    save(store / "rolled-back.json", {"uid": uid, "original": str(old), "fingerprints": restored})


def transaction(row, store, *, checked, simulate_failure=False, rehearsal=False):
    uid = row["uid"]
    doc = read_yaml(REGISTRY)
    before = Registry.load().resolve(uid).row
    old = Path(before["path"])
    new = old.with_name(before["canonical_name"])
    require(
        str(old) == row["old_path"]
        and str(new) == row["new_path"]
        and before["dataset_digest"] == row["old_fingerprint"],
        "계획과 현재 경로 불일치",
    )
    require(not os.path.lexists(new) and old.is_dir() and not old.is_symlink(), "대상 경로 충돌")
    require(before["status"] == row["validation_status"] == "verified", "미검증 대상")
    store.mkdir(parents=True, exist_ok=False)
    inode = old.stat().st_ino
    if not rehearsal:
        require(
            inode == read_json(STATE / "baseline.json")["inodes"][old.name],
            "원래 폴더의 inode 변경",
        )
    prior = read_json(BASE / "trees" / (old.name + ".json"))["tree"]
    require(tree(old) == prior, "이동 전 원본 파일 불일치")
    files = make_files(before, store)
    meta = new.parent / "metadata" / new.name
    require(not any(os.path.lexists(p) for p in [*files, meta]), "생성 경로 충돌")
    after = registry_row(doc, uid)
    after["path"] = str(new)
    if before["dvc_pointer"]:
        pointer = new.with_suffix(".dvc")
        after.update(
            original_pointer=before["dvc_pointer"],
            original_pointer_sha256=before["pointer_sha256"],
            original_pointer_commit=before["pointer_commit"],
            dvc_pointer=str(pointer),
            pointer_sha256=hashlib.sha256(files[pointer].encode()).hexdigest(),
            pointer_commit=None,
        )
    if after.get("split_plan") and Path(after["split_plan"]).parent == old:
        after["split_plan"] = str(new / Path(after["split_plan"]).name)
    Registry(doc["releases"], Path("."))
    journal = {
        "before": before,
        "after": after,
        "inode": inode,
        "tree": prior,
        "metadata": meta.with_name(old.name).is_dir(),
        "files": {str(k): hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()},
    }
    save(store / "journal.json", journal)
    try:
        if before["dvc_pointer"]:
            atomic_text(IGNORE, IGNORE.read_text() + marker(uid, old))
        for file, text in files.items():
            with file.open("x", encoding="utf-8") as stream:
                stream.write(text)
        old.rename(new)
        old.symlink_to(new.name, target_is_directory=True)
        if journal["metadata"]:
            meta.symlink_to(old.name, target_is_directory=True)
        require(
            old.samefile(new) and not new.is_symlink() and new.stat().st_ino == inode,
            "실제 폴더 이동 오류",
        )
        if journal["metadata"]:
            require(meta.samefile(meta.with_name(old.name)), "보조 메타데이터 오류")
        atomic_text(REGISTRY, dump(doc))
        if simulate_failure:
            raise ValueError("격리 롤백 시험")
        print("해시 대조", uid, new, flush=True)
        result = reference_check(before, new, checked)
        require(tree(new) == prior, "이동 후 실제 트리 불일치")
        if not rehearsal and after["dvc_pointer"]:
            require(
                json.loads(dvc(Path.cwd(), "status", "--json", after["dvc_pointer"])) == {},
                "이동한 DVC 데이터 변경",
            )
        restoration = restore_check(after, store, prior)
        save(
            store / "verified.json",
            {
                "uid": uid,
                "path": str(new),
                "old_path": str(old),
                "inode": inode,
                "tree": prior,
                "fingerprints": result,
                "restore": restoration,
            },
        )
        print("이동 검증 통과", str(new), flush=True)
    except BaseException as error:
        save(store / "error.json", {"error": str(error)})
        rollback(store)
        raise


def refresh_plan():
    rows = read_csv(INITIAL)
    for r in rows:
        if not r["stage"]:
            continue
        store = STATE / r["uid"]
        if (store / "rolled-back.json").is_file():
            r["physical_status"] = "rolled_back"
        elif (store / "verified.json").is_file():
            r["physical_status"] = "renamed"
        elif store.is_dir():
            r["physical_status"] = "incomplete"
    atomic_text(PLAN, csv_text(rows))
    return rows


def execute(action, target):
    require(
        git("branch", "--show-current") == "feat/phase2-eval"
        and (
            git("rev-parse", "HEAD") == HEAD
            or (action == "rollback" and git("merge-base", HEAD, "HEAD") == HEAD)
        ),
        "기준 변경",
    )
    baseline = read_json(STATE / "baseline.json")
    if not INITIAL.exists():
        require(
            sha256_file(REGISTRY) == baseline["registry"] and sha256_file(PLAN) == baseline["plan"],
            "계획 변경",
        )
        shutil.copy2(PLAN, INITIAL)
    require(sha256_file(INITIAL) == baseline["plan"], "원본 계획 변경")
    rows = refresh_plan()
    require(target in baseline["eligible"] or target == "remaining", "검증된 UID만 지정하세요.")
    if action == "rollback":
        require(target in baseline["eligible"], "롤백 UID가 없습니다.")
        rollback(STATE / target)
        refresh_plan()
        return
    require(action == "apply", "지원하지 않는 동작")
    require(
        not any(r["physical_status"] == "incomplete" for r in rows),
        "중단된 이동의 복구가 먼저 필요합니다.",
    )
    require((STATE / "rehearsal.json").is_file(), "격리 실패 복구 시험 누락")
    require(not (STATE / "stop").exists(), "복구 확인 필요")
    (BASE / "physical-started").touch(exist_ok=True)
    checked = {}
    for r in rows:
        if r["physical_status"] != "ready" or not (
            target == r["uid"] or target == "remaining" and r["stage"] == "3"
        ):
            continue
        for stage in range(1, int(r["stage"])):
            require((STATE / f"stage-{stage}.json").exists(), "대표 이동 검증 누락")
        if r["profile"] == "full":
            require((STATE / "service.json").exists(), "기존 검수본 보호 확인 필요")
        with sqlite3.connect("file:outputs/mlflow/mlflow.db?mode=ro", uri=True) as db:
            require(
                not db.execute("select 1 from runs where status='RUNNING' limit 1").fetchone(),
                "활성 실행과 충돌합니다.",
            )
        require(
            all(
                read_json(p).get("status") == "completed"
                for p in Path("outputs/runs/detect").glob("*/run.json")
            ),
            "활성 로컬 실행과 충돌합니다.",
        )
        store = STATE / r["uid"]
        try:
            transaction(r, store, checked=checked)
        except BaseException:
            if not (store / "rolled-back.json").is_file() and (store / "journal.json").exists():
                (STATE / "stop").touch()
            raise
        finally:
            refresh_plan()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("physical.py apply|rollback UID")
    with (STATE / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(*sys.argv[1:])
