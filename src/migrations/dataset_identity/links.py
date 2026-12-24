"""복구한 실제 폴더에서만 누락된 호환 링크를 만든다. 기본 동작은 진단이다."""

import os
import sys
from pathlib import Path

from src.migrations.dataset_identity.batches import BASE, require

from data.registry import Registry
from utils.file_io import read_json, sha256_file


def references(registry):
    """폴더 이름, 공유 이미지와 보조 메타데이터를 분리한다."""
    for row in registry.rows:
        folder = Path(row["path"])
        if row["status"] != "verified" or folder.name != row["canonical_name"]:
            continue
        if not folder.is_dir() or folder.is_symlink():
            raise FileNotFoundError(f"실제 폴더부터 복원하세요: {folder}")
        if row.get("metadata_sha256"):
            require(
                sha256_file(folder / "metadata.yaml") == row["metadata_sha256"],
                "원본 메타데이터 변경",
            )
            require(sha256_file(folder / "manifest.csv") == row["manifest_sha256"], "manifest 변경")
        if row.get("dvc_pointer"):
            require(sha256_file(Path(row["dvc_pointer"])) == row["pointer_sha256"], "포인터 변경")
        old = row["aliases"][0]
        yield folder.with_name(old), folder.name
        meta = folder.parent / "metadata" / old
        if meta.is_dir():
            yield meta.with_name(folder.name), meta.name
        for name, target in row.get("links", {}).items():
            rel = Path(name)
            require(
                rel.parts[0] == "images"
                and ".." not in rel.parts
                and len(rel.parts) in (1, 2)
                and not Path(target).is_absolute(),
                "잘못된 링크 명세",
            )
            if len(rel.parts) == 2:
                require(not (folder / "images").is_symlink(), "외부 폴더에는 링크를 쓰지 않습니다.")
            resolved = Path(os.path.normpath((folder / rel).parent / target))
            require(
                resolved.is_relative_to("data/processed") or resolved.is_relative_to("data/raw"),
                "프로젝트 외부 링크 거부",
            )
            yield folder / rel, target


def materialize(registry, apply=False):
    links = dict(references(registry))
    missing = {}
    for link, target in links.items():
        if os.path.lexists(link):
            require(link.is_symlink() and link.readlink() == Path(target), f"경로 충돌: {link}")
        else:
            missing[link] = target
    if not apply:
        return list(missing) + [p for p in links if p.is_symlink() and not p.is_dir()]
    created = []
    try:
        for link, target in missing.items():
            link.parent.mkdir(exist_ok=True, parents=True)
            link.symlink_to(target, target_is_directory=True)
            created.append(link)
        for link in links:
            require(link.is_dir(), f"복원되지 않은 링크 대상: {link}")
    except BaseException:
        for link in reversed(created):
            if link.is_symlink() and link.readlink() == Path(missing[link]):
                link.unlink()
        raise
    return created


def historical_training():
    """이미지·배정·정답이 복원본과 일치한 과거 MLflow URI를 연결한다."""
    old = Path("data/processed/detect-person-all-640")
    current = old.parent / "full" / old.name
    original = read_json(BASE / "historical-train.json")
    require(original == read_json(BASE / "checks" / f"{old.name}.json"), "과거 스냅샷 불일치")
    require(sha256_file(current / "manifest.csv") == original["manifest_sha256"], "배정표 불일치")
    for split, sha in original["annotation_hashes"].items():
        require(sha256_file(current / "annotations" / f"{split}.json") == sha, "학습 라벨 불일치")
    if not os.path.lexists(old):
        old.symlink_to(Path("full") / old.name, target_is_directory=True)
    require(old.is_symlink() and old.samefile(current), "과거 경로 충돌")


if __name__ == "__main__":
    if sys.argv[1:] == ["--historical-training"]:
        historical_training()
    elif sys.argv[1:] in ([], ["--apply"]):
        result = materialize(Registry.load(), bool(sys.argv[1:]))
        print("생성한 링크" if sys.argv[1:] else "누락된 링크", len(result))
        for p in result:
            print(p)
        if not sys.argv[1:] and result:
            raise SystemExit(1)
    else:
        raise SystemExit("links.py [--apply | --historical-training]")
