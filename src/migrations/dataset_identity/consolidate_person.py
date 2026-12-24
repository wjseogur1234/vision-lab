"""101의 두 사본을 표준 폴더로 연결한다. 원래 폴더는 복구 위치에 보관한다."""

import fcntl
import json
import os
import sys
from pathlib import Path

from src.migrations.dataset_identity.batches import atomic_text, dump, require
from src.migrations.dataset_identity.links import materialize
from src.migrations.dataset_identity.person_check import FULL, OUT, PAIRS, sources, stamps
from src.migrations.dataset_identity.physical import IGNORE, dvc, tree

from data.registry import REGISTRY, Registry
from tracking.provenance import collect, dataset_info
from utils.file_io import read_json, read_yaml, sha256_file, write_json

ORIGINALS = OUT / "originals"
JOURNAL = OUT / "journal.json"
EXCLUSIONS = (
    "\n# person 원본 포인터는 이전 스냅샷 복구에만 사용한다.\n"
    "/data/processed/full/person.dvc\n/data/processed/full/person/\n"
)


def check_files(merged):
    proof = read_json(OUT / "before.json")
    registry = Registry.load()
    for alias, target in PAIRS.items():
        original = (ORIGINALS if merged else FULL) / alias
        folder = FULL / target
        expected = proof["pairs"][alias]
        require(original.is_dir() and not original.is_symlink(), f"원본 폴더 오류: {alias}")
        require(folder.is_dir() and not folder.is_symlink(), f"대표 폴더 오류: {target}")
        require(tree(original) == expected["original_tree"], "원본 사본 변경")
        require(tree(folder) == expected["canonical_tree"], "대표본 변경")
        row = registry.lookup(alias)
        require(row["uid"] == expected["uid"] and row["canonical_name"] == target, "UID 충돌")
        require(row["fingerprints"] == expected["fingerprints"], "지문 변경")
        require(registry.resolve(alias).folder.samefile(FULL / alias), "기존 이름 조회 불일치")
        if merged:
            link = FULL / alias
            require(link.is_symlink() and link.readlink() == Path(target), "이전 이름 링크 오류")
            require(link.samefile(folder), "대표본 연결 실패")
            for ref in [alias, target, row["uid"], row["release_key"], row["aliases"][0]]:
                require(registry.resolve(ref).folder.samefile(folder), f"조회 불일치: {ref}")
            tags = collect(link, Path.cwd())
            info = dataset_info(link, Path.cwd(), tags)
            require(tags["dataset_hash"] == row["dataset_hash"], "신규 실행 버전 오류")
            require(info["dvc"].get("content_hash") == row["pointer_md5"], "현재 포인터 불일치")
        for name in (alias, target):
            cfg = read_yaml(Path("configs/data") / (name + ".yaml"))
            root = Path(cfg["path"]).relative_to("/app")
            require(root.samefile(FULL / name), "학습 YAML 경로 불일치")
            for split, label in cfg["annotations"].items():
                require((root / label).is_file() and Path(cfg[split]).is_dir(), "학습 입력 누락")
    files = [Path("data/raw") / n for n in sources(FULL / "person")]
    require(stamps(files) == proof["raw_stamp"], "이미지 검사 이후 원본이 바뀌었습니다.")
    for pointer, evidence in read_json(OUT / "dvc-before.json").items():
        require(sha256_file(Path(pointer)) == evidence["sha256"], f"포인터 변경: {pointer}")
    require(not materialize(registry), "누락 링크")
    require(json.loads(dvc(Path.cwd(), "status", "--json")) == {}, "DVC 상태 불일치")


def plan():
    check_files(False)
    proof = read_json(OUT / "before.json")
    require(sha256_file(REGISTRY) == proof["registry_sha256"], "등록 목록 변경")
    review = read_json(OUT / "review-before.json")["registrations"]
    doc = read_yaml(REGISTRY)
    for alias, target in PAIRS.items():
        row = Registry(doc["releases"], Path.cwd()).lookup(target)
        replica = row["replicas"].pop(alias)
        if not row["replicas"]:
            del row["replicas"]
        for source in (row, replica):
            saved = source["fiftyone"]
            actual = review[saved["name"]]
            require(saved["registration_id"] == actual["id"] and row["uid"] == actual["uid"],
                    "검수 등록 ID 불일치")
        row.setdefault("alias_history", {})[alias] = replica
    Registry(doc["releases"], Path.cwd())
    return {
        "registry": REGISTRY.read_text(), "updated": dump(doc), "ignore": IGNORE.read_text(),
        "inodes": {name: (FULL / name).stat().st_ino for name in PAIRS},
    }


def rollback():
    journal = read_json(JOURNAL)
    require(REGISTRY.read_text() in (journal["registry"], journal["updated"]), "등록 목록 외부 변경")
    require(IGNORE.read_text() in (journal["ignore"], journal["ignore"] + EXCLUSIONS),
            "DVC 제외 규칙 외부 변경")
    for name, target in PAIRS.items():
        saved, old = ORIGINALS / name, FULL / name
        source = saved if saved.exists() else old
        require(not source.is_symlink() and source.stat().st_ino == journal["inodes"][name],
                "보관 폴더 확인 필요")
        if saved.exists() and os.path.lexists(old):
            require(old.is_symlink() and old.readlink() == Path(target), "기존 경로 충돌")
    for name in reversed(PAIRS):
        saved, old = ORIGINALS / name, FULL / name
        if saved.exists():
            if old.is_symlink():
                old.unlink()
            saved.rename(old)
    atomic_text(REGISTRY, journal["registry"])
    atomic_text(IGNORE, journal["ignore"])
    check_files(False)
    write_json(OUT / "rolled-back.json", {"restored": list(PAIRS)})


def apply():
    if JOURNAL.exists():
        check_files(True)
        return
    journal = plan()
    ORIGINALS.mkdir(exist_ok=False)
    write_json(JOURNAL, journal)
    try:
        atomic_text(IGNORE, journal["ignore"] + EXCLUSIONS)
        for name, target in PAIRS.items():
            old = FULL / name
            require(old.stat().st_ino == journal["inodes"][name], "원본 폴더 변경")
            old.rename(ORIGINALS / name)
            old.symlink_to(target, target_is_directory=True)
        atomic_text(REGISTRY, journal["updated"])
        check_files(True)
    except BaseException:
        rollback()
        raise
    write_json(OUT / "merged.json", {"links": PAIRS, "registry_sha256": sha256_file(REGISTRY)})


if __name__ == "__main__":
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sys.argv[1:] == ["--apply"]:
            apply()
        elif sys.argv[1:] == ["--rollback"]:
            rollback()
        elif not sys.argv[1:]:
            check_files(True)
        else:
            raise SystemExit("consolidate_person.py [--apply | --rollback]")
    print("101 표준 경로와 원본 검증 통과")
