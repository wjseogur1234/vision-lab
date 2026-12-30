"""데이터셋과 등록 목록을 읽기만 하고 결과를 표준 출력으로 보낸다."""

import json
import sys
from pathlib import Path

from data.fingerprint import fingerprint
from data.registry import Registry
from tracking.provenance import dataset_hash_source
from utils.dataset_paths import FOLDERS, PROCESSED, directory_for, profile_for


def audit(folder: Path, registry: Registry) -> dict:
    name, profile = folder.name, profile_for(folder.parent.name)
    entry = {"profile": profile, "name": name, "status": "unverified"}
    if not (folder / "manifest.csv").exists() and not registry.candidates(name, profile):
        return {**entry, "reason": "COCO 목록 없음"}
    value, source = dataset_hash_source(folder)
    entry.update(dataset_hash=value, hash_source=source)
    try:
        if source in {"invalid-pointer", "missing-input"}:
            raise ValueError("포인터 또는 해시 입력을 확인하세요.")
        if registry.candidates(name, profile):
            selected = registry.resolve(name, profile=profile, folder=folder.absolute())
            entry.update(selected.verify(), uid=selected.row["uid"], status="verified")
        else:
            entry.update(fingerprint(folder, strict=False))
            if entry["cross_split_images"]:
                entry.update(status="conflict", reason="분할 간 중복 이미지")
    except (ValueError, OSError, KeyError) as exc:
        entry.update(status="conflict", reason=str(exc))
    return entry


def main(reference=None, profile=None):
    if profile and directory_for(profile) not in FOLDERS:
        raise SystemExit("폴더는 raw 또는 smoke입니다.")
    registry = Registry.load()
    profiles = (directory_for(profile),) if profile else FOLDERS
    if reference and registry.candidates(reference):
        folders = [registry.resolve(reference, profile=profile).folder]
    else:
        folders = [
            p
            for scope in profiles
            for p in sorted((PROCESSED / scope).iterdir())
            if p.is_dir()
            and not p.is_symlink()
            and p.name != "metadata"
            and (not reference or p.name == reference)
        ]
    if not folders:
        raise SystemExit("데이터셋을 찾을 수 없습니다.")
    failed = False
    for folder in folders:
        row = audit(folder, registry)
        print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
        failed |= row["status"] == "conflict"
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) > 3 or "--help" in sys.argv:
        raise SystemExit("audit_dataset_identity.py [기존 이름·UID·릴리스 키] [프로필]")
    main(*sys.argv[1:])
