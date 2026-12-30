"""주 DVC 캐시와 현행 보조 자료로 별도 작업 공간에서 복원을 검증한다."""

import json
import shutil
import sys
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

from src.migrations.dataset_identity.batches import require
from src.migrations.dataset_identity.links import materialize
from src.migrations.dataset_identity.physical import dvc, new_store, tree

from data.registry import REGISTRY, Registry
from utils.file_io import read_csv, read_json, read_yaml, sha256_file

PRODUCTION = Path("data/processed/raw")
LEGACY = Path("data/processed/full")
CONFIG = Path("configs/data")


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def restore(dest, supplement):
    original = PRODUCTION if (supplement / PRODUCTION).is_dir() else LEGACY
    registry = Registry.load()
    rows = [row for row in registry.rows if row["status"] == "verified"]
    require(rows, "등록된 데이터셋이 없습니다.")
    folders = [Path(row["path"]) for row in rows]
    folders.extend([PRODUCTION / "detect-person-all", PRODUCTION / "detect-person-all-640"])
    pointers = [folder.with_suffix(".dvc") for folder in folders]
    pointers.extend(CONFIG.glob("*.yaml.dvc"))
    new_store(dest)
    copy(REGISTRY, dest / REGISTRY)
    for row in rows:
        registry.resolve(row["uid"])
        evidence = Path(row["evidence_ref"])
        require(
            any(
                item["uid"] == row["uid"]
                and item["digest"] == row["dataset_digest"]
                and item["status"] == "verified"
                for item in read_csv(evidence)
            ),
            f"등록 근거 불일치: {row['uid']}",
        )
        copy(evidence, dest / evidence)
    for pointer in pointers:
        copy(pointer, dest / pointer)
    dvc(dest, "checkout")
    require(json.loads(dvc(dest, "status", "--json")) == {}, "복원 DVC 상태 오류")
    print("포인터 복원", len(pointers), flush=True)
    shutil.copytree("configs/prep", dest / "configs/prep")
    (dest / "data/raw").symlink_to(Path("data/raw").absolute(), target_is_directory=True)
    for name in ("detect-person-all-2split", "detect-person-all-640-2split"):
        folders.append(PRODUCTION / name)
    for folder in [*folders[-2:], PRODUCTION / "metadata", PRODUCTION / "detect-person-all/images"]:
        shutil.copytree(supplement / original / folder.relative_to(PRODUCTION), dest / folder, symlinks=True)
    for config in (supplement / CONFIG).glob("*.yaml"):
        target = dest / CONFIG / config.name
        require(not target.exists(), f"DVC 설정과 중복: {config}")
        target.write_bytes(config.read_bytes().replace(b"data/processed/full/", b"data/processed/raw/"))
    with chdir(dest):
        restored = Registry.load()
        materialize(restored, apply=True)
        require(not materialize(restored), "복원 링크 미완료")
        for row in rows:
            for name in [row["uid"], *row["aliases"]]:
                require(
                    restored.resolve(name).folder.samefile(row["path"]), f"조회 오류: {name}"
                )
    for folder in [*folders, PRODUCTION / "metadata"]:
        require(
            tree(dest / folder) == tree(folder), f"복원 파일 또는 링크 불일치: {folder}"
        )
    for config in CONFIG.glob("*.yaml"):
        require(sha256_file(config) == sha256_file(dest / config), f"설정 불일치: {config}")
        cfg = read_yaml(dest / config)
        for split, rel in cfg["annotations"].items():
            root = dest / Path(cfg[split]).relative_to("/app")
            labels = dest / Path(cfg["path"]).relative_to("/app") / rel
            for image in read_json(labels)["images"]:
                require((root / image["file_name"]).is_file(), f"이미지 누락: {config}")
    print("복원 검증 통과", len(folders), flush=True)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("restore_check.py <현행 보조 자료 폴더>")
    supplement = Path(sys.argv[1])
    if not any((supplement / p).is_dir() for p in (PRODUCTION, LEGACY)) or not (supplement / CONFIG).is_dir():
        raise SystemExit(f"보조 자료 폴더를 확인하세요: {supplement}")
    with TemporaryDirectory(dir="data/interim") as tmp:
        restore(Path(tmp) / "workspace", supplement)


if __name__ == "__main__":
    main()
