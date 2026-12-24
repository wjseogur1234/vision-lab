"""각 단계의 실제 폴더와 원본 이름·새 키·설정·공유 링크 조회를 확인한다."""

import sys
from pathlib import Path

from src.migrations.dataset_identity.batches import BACKUP, require
from src.migrations.dataset_identity.plan import PLAN, STATE

from data.registry import Registry
from tracking.provenance import dataset_hash_source
from utils.dataset_paths import recorded_path
from utils.file_io import read_csv, read_json, read_yaml, sha256_file, write_json


def main(stage):
    registry = Registry.load(Path.cwd())
    moves = read_csv(PLAN)
    proofs = []
    for move in moves:
        if not move["stage"] or int(move["stage"]) > stage:
            continue
        uid = move["uid"]
        old = Path(move["old_path"])
        new = Path(move["new_path"])
        result = read_json(STATE / uid / "verified.json")
        require(
            move["physical_status"] == "renamed" and new.is_dir() and not new.is_symlink(),
            "실제 이동 확인 실패",
        )
        require(
            old.is_symlink() and old.samefile(new) and old.stat().st_ino == result["inode"],
            "원래 경로 연결 오류",
        )
        first = registry.resolve(uid)
        row = first.row
        require(
            result["fingerprints"] == row["fingerprints"]
            and result["fingerprints"]["dataset"] == move["old_fingerprint"],
            "검증 지문 불일치",
        )
        for ref in [old.name, new.name, row["release_key"], uid]:
            selected = registry.resolve(ref)
            require(selected.folder.samefile(new) and selected.row["uid"] == uid, "새 조회 불일치")
            require(
                dataset_hash_source(selected.folder) == (row["dataset_hash"], row["hash_source"]),
                "호환 해시 변경",
            )
        for ref in [old, Path("/app") / old, Path("/app/data/processed") / old.name]:
            require(recorded_path(ref, Path.cwd()).samefile(new), "기록 경로 불일치")
        if row.get("original_pointer"):
            pointer = Path(row["original_pointer"])
            require(
                sha256_file(pointer)
                == sha256_file(BACKUP / pointer)
                == row["original_pointer_sha256"],
                "원본 포인터 변경",
            )
        if row.get("classes"):
            for name in (old.name, new.name):
                cfg = Path("configs/data") / (name + ".yaml")
                if name == old.name:
                    require(sha256_file(cfg) == sha256_file(BACKUP / cfg), "기존 YAML 변경")
                meta = read_yaml(cfg)
                require(
                    Path(meta["path"]).samefile(new) and meta["names"] == {0: "person"},
                    "설정 불일치",
                )
                for split, annotation in meta["annotations"].items():
                    require(
                        Path(meta[split]).is_dir() and (new / annotation).is_file(),
                        "설정 파일 연결 오류",
                    )
            source = old.parent / "metadata" / old.name
            if source.exists():
                require(source.samefile(source.with_name(new.name)), "metadata 경로 불일치")
        proofs.append(
            {
                "uid": uid,
                "inode": new.stat().st_ino,
                "dataset": move["old_fingerprint"],
                "verified": True,
            }
        )
    for link in Path("data/processed").rglob("*"):
        if link.is_symlink():
            require(link.exists(), f"끊긴 이미지 링크: {link}")
    require(len(proofs) == (stage if stage in (1, 2) else len(registry.rows)), "변경 건수 불일치")
    write_json(STATE / f"stage-{stage}.json", proofs)
    print("단계별 대조 통과", stage, len(proofs))


if __name__ == "__main__":
    main(int(sys.argv[1]))
