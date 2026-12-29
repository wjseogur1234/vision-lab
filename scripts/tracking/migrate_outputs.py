"""기존 디렉토리를 옮기고, 이전 실행의 경로는 상대 링크로 유지한다."""

import argparse
import os
from pathlib import Path


def _moves(source, target):
    if source.is_symlink():
        if source.resolve() != target.resolve():
            raise ValueError(f"호환 경로 충돌: {source}")
        return
    if not source.exists():
        return
    if target.is_symlink():
        raise ValueError(f"링크 대상에 병합할 수 없습니다: {target}")
    if not target.exists():
        yield source, target
        return
    if not source.is_dir() or not target.is_dir():
        raise FileExistsError(f"이관 경로 충돌: {source} → {target}")
    # 새 Git 체크아웃에 가중치 DVC 포인터가 먼저 존재할 수 있다.
    for child in source.iterdir():
        yield from _moves(child, target / child.name)
    yield source, None


def migrate(outputs, *, apply=False):
    mappings = {
        outputs / "runs": outputs / "workspace",
        outputs / "data": outputs / "fiftyone/audit",
    }
    moves = [move for old, new in mappings.items() for move in _moves(old, new)]
    if apply:
        for source, target in moves:
            if target is None:
                source.rmdir()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                source.rename(target)
        for old, new in mappings.items():
            new.mkdir(parents=True, exist_ok=True)
            if not old.is_symlink():
                old.symlink_to(os.path.relpath(new, outputs), target_is_directory=True)
        (outputs / "fiftyone/exports").mkdir(parents=True, exist_ok=True)
    return sum(target is not None for _, target in moves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="충돌 확인 후 경로 이관")
    args = parser.parse_args()
    count = migrate(Path("outputs"), apply=args.apply)
    print("경로 이관" if args.apply else "이관 예정", count)
