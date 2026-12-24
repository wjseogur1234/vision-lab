"""복사본에서만 실제 파일 이동과 의도적 실패 후 복원을 검사한다."""

import shutil
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

from src.migrations.dataset_identity import physical
from src.migrations.dataset_identity.batches import BACKUP, BASE, require
from src.migrations.dataset_identity.physical import rollback, save, transaction
from src.migrations.dataset_identity.plan import PLAN, STATE

from data.registry import REGISTRY
from utils.file_io import read_csv, read_json, sha256_file


def main():
    root = Path.cwd()
    physical.CACHE = (BACKUP / "restore/.dvc/cache").resolve()
    candidates = [r for r in read_csv(PLAN) if r["stage"] in ("1", "2")]
    require(len(candidates) == 2, "대표 표본 누락")
    records = []
    for r in candidates:
        with TemporaryDirectory(dir=STATE) as temp:
            tmp = Path(temp)
            path = Path(r["old_path"])
            (tmp / path.parent).mkdir(parents=True)
            shutil.copytree(path, tmp / path, symlinks=True)
            shutil.copytree("configs/data", tmp / "configs/data", symlinks=True)
            shutil.copytree("configs/prep", tmp / "configs/prep")
            shutil.copytree("data/registry", tmp / "data/registry")
            shutil.copy2(".dvcignore", tmp / ".dvcignore")
            shutil.copytree(BASE / "trees", tmp / BASE / "trees")
            (tmp / "data/raw").symlink_to((BACKUP / "snapshot/data/raw").resolve())
            (tmp / BACKUP).symlink_to((root / BACKUP).resolve())
            if path.with_suffix(".dvc").is_file():
                shutil.copy2(path.with_suffix(".dvc"), tmp / path.with_suffix(".dvc"))
            if (path / "images").is_symlink():
                target = (path / "images").readlink()
                alias = path.parent / target.parts[1]
                (tmp / alias).symlink_to((BACKUP / "restore" / alias).resolve())
            meta = path.parent / "metadata" / path.name
            if meta.is_dir():
                shutil.copytree(meta, tmp / meta)
            with chdir(tmp):
                registry_hash = sha256_file(REGISTRY)
                inode = path.stat().st_ino
                try:
                    transaction(
                        r, Path("failure"), checked={}, simulate_failure=True, rehearsal=True
                    )
                except ValueError as e:
                    if str(e) != "격리 롤백 시험":
                        raise
                else:
                    raise RuntimeError("실패 주입이 동작하지 않았습니다.")
                require(
                    path.stat().st_ino == inode and sha256_file(REGISTRY) == registry_hash,
                    "실패 롤백 불일치",
                )
                store = Path("success")
                transaction(r, store, checked={}, rehearsal=True)
                verified = read_json(store / "verified.json")
                rollback(store)
                require(not path.is_symlink() and path.stat().st_ino == inode, "복구 inode 불일치")
                require(
                    not Path(r["new_path"]).exists() and sha256_file(REGISTRY) == registry_hash,
                    "등록 복구 오류",
                )
                require(
                    (root / ".dvcignore").read_bytes() == Path(".dvcignore").read_bytes(),
                    "포인터 제외 규칙 복구 오류",
                )
                records.append(
                    {
                        "uid": r["uid"],
                        "moved": verified,
                        "restored": read_json(store / "rolled-back.json"),
                        "injected": read_json(Path("failure/rolled-back.json")),
                    }
                )
    save(STATE / "rehearsal.json", records)
    print("대표 이동, 강제 실패 복구, 정상 복귀 통과")


if __name__ == "__main__":
    main()
