"""전환 전 실행·설정·MLflow·DVC의 첫 복구 지점을 만든다. 기존 백업은 덮어쓰지 않는다."""

import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

from src.migrations.dataset_identity.batches import BACKUP, BASE, HEAD, require
from src.migrations.dataset_identity.physical import dvc
from src.migrations.dataset_identity.plan import git

from utils.file_io import sha256_file, write_json


def file_hashes(folder: Path):
    return {
        str(p.relative_to(folder)): sha256_file(p) for p in sorted(folder.rglob("*")) if p.is_file()
    }


def copy_checked(source: Path, target: Path):
    shutil.copytree(source, target, symlinks=True)
    actual = file_hashes(target)
    require(actual == file_hashes(source), f"보존본 불일치: {source}")
    write_json(BACKUP / (source.name + "-sha256.json"), actual)


def create():
    require(git("rev-parse", "HEAD") == HEAD, "기준 커밋 변경")
    require(not (BASE / "physical-started").exists(), "이동 전 전용 명령입니다.")
    require(not BACKUP.exists(), "기존 복구 지점이 있습니다.")
    os.umask(0o077)
    BACKUP.mkdir(parents=True)
    with (
        sqlite3.connect("file:outputs/mlflow/mlflow.db?mode=ro", uri=True) as original,
        sqlite3.connect(BACKUP / "mlflow.db") as db,
    ):
        original.backup(db)
        require(db.execute("pragma integrity_check").fetchone()[0] == "ok", "SQLite 복원 실패")
        require(not db.execute("select 1 from runs where status='RUNNING'").fetchone(), "실행 중")
    copy_checked(Path("outputs/mlflow/artifacts"), BACKUP / "artifacts")
    for folder in ["configs", "outputs/runs", "outputs/reports", "outputs/data"]:
        copy_checked(Path(folder), BACKUP / folder)
    pointers = list(Path("data/processed/full").glob("*.dvc"))
    for ptr in pointers:
        (BACKUP / ptr.parent).mkdir(parents=True, exist_ok=True)
        shutil.copy2(ptr, BACKUP / ptr)
    status = dvc(Path.cwd(), "status", "--json", *map(str, pointers))
    require(json.loads(status) == {}, "기존 DVC 상태 확인 필요")
    (BACKUP / "dvc-before.json").write_text(status)
    dest = BACKUP / "restore"
    dest.mkdir()
    dvc(dest, "init", "--no-scm")
    shutil.copytree(".dvc/cache", dest / ".dvc/cache", dirs_exist_ok=True)
    for ptr in [
        *pointers,
        *Path("configs/data").glob("*.dvc"),
        *Path("outputs/runs").rglob("*.dvc"),
    ]:
        (dest / ptr.parent).mkdir(exist_ok=True, parents=True)
        shutil.copy2(ptr, dest / ptr)
    (BACKUP / "dvc-checkout.log").write_text(dvc(dest, "checkout"))
    (BACKUP / "dvc-status.log").write_text(dvc(dest, "status", "--json"))
    shutil.copytree("data/processed", BACKUP / "snapshot/data/processed", symlinks=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["--create"]:
        raise SystemExit("최초 복구 지점을 만들 때만 --create를 사용합니다.")
    create()
