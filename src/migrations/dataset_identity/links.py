"""호환 링크를 복구하고 같은 이미지 폴더를 가리키는 링크를 단축한다. 기본 동작은 진단이다."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from src.migrations.dataset_identity.batches import require

from data.registry import Registry
from utils.file_io import sha256_file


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
        for alias in row.get("alias_history", {}):
            yield folder.with_name(alias), folder.name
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

    # 등록 보류 혼합본의 프레임 링크는 보조 자료에서 복원된다.
    mixed = Path("data/processed/raw/detect-person-all")
    images = mixed / "images"
    if images.is_dir() and not mixed.is_symlink() and not images.is_symlink():
        yield images / "aihub110-frames", "../../aihub110-frames-v1"


def _replace(link, old, target):
    with TemporaryDirectory(dir=link.parent) as tmp:
        staged = Path(tmp) / "link"
        staged.symlink_to(target, target_is_directory=True)
        require(link.is_symlink() and link.readlink() == old, f"경로 충돌: {link}")
        staged.replace(link)


def materialize(registry, apply=False):
    links = dict(references(registry))
    missing = {}
    updates = {}
    for link, target in links.items():
        if os.path.lexists(link):
            require(link.is_symlink(), f"경로 충돌: {link}")
            if link.readlink() != Path(target):
                require(link.name == "images" or link.parent.name == "images", f"경로 충돌: {link}")
                updates[link] = link.readlink()
        else:
            missing[link] = target
    if not apply:
        broken = [p for p in links if p not in updates and p.is_symlink() and not p.is_dir()]
        return [*missing, *updates, *broken]
    created = []
    changed = []
    try:
        for link, target in missing.items():
            link.parent.mkdir(exist_ok=True, parents=True)
            link.symlink_to(target, target_is_directory=True)
            created.append(link)
        for link in links:
            require(link.is_dir(), f"복원되지 않은 링크 대상: {link}")
        for link in updates:
            require(link.samefile(link.parent / links[link]), f"이미지 대상 불일치: {link}")
        for link, old in updates.items():
            _replace(link, old, links[link])
            changed.append(link)
    except BaseException:
        for link in reversed(changed):
            _replace(link, Path(links[link]), updates[link])
        for link in reversed(created):
            if link.is_symlink() and link.readlink() == Path(missing[link]):
                link.unlink()
        raise
    return created + changed


if __name__ == "__main__":
    if sys.argv[1:] in ([], ["--apply"]):
        result = materialize(Registry.load(), bool(sys.argv[1:]))
        print("처리한 링크" if sys.argv[1:] else "확인할 링크", len(result))
        for p in result:
            print(p)
        if not sys.argv[1:] and result:
            raise SystemExit(1)
    else:
        raise SystemExit("links.py [--apply]")
