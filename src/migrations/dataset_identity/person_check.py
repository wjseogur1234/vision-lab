"""공유 이미지의 실제 바이트와 101 두 쌍의 독립된 manifest·COCO를 검증한다."""

import csv
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from src.migrations.dataset_identity.batches import BASE, require
from src.migrations.dataset_identity.physical import dvc, new_store, tree

from data.dataset_input import resolve_image_root
from data.fingerprint import _image, _stamp, digest
from data.registry import REGISTRY, Registry
from utils.file_io import read_yaml, sha256_file, write_json

OUT = BASE / "person-consolidation"
PAIRS = {"person": "aihub101-person-s3-location-v1", "person-2split": "aihub101-person-s2-location-v1"}
FULL = Path("data/processed/full")


def sources(folder):
    with (folder / "manifest.csv").open(encoding="utf-8-sig") as stream:
        return sorted(r["file_name"] for r in csv.DictReader(stream))


def stamps(files):
    return digest([(str(p), _stamp(p)) for p in files])


def verify_pointers():
    """활성 경로에서 이전 포인터를 checkout하지 않는다. 세 이름을 별도 경로에 복원한다."""
    evidence = {}
    with TemporaryDirectory(dir=OUT) as workspace:
        dest = Path(workspace) / "repo"
        new_store(dest)
        for name in ("person", "aihub101-ped", PAIRS["person"]):
            for ptr in (FULL / f"{name}.dvc", Path("configs/data") / f"{name}.yaml.dvc"):
                commit = subprocess.check_output(
                    ["git", "log", "-1", "--format=%H", "--", ptr], text=True,
                ).strip()
                original = subprocess.check_output(["git", "show", f"{commit}:{ptr}"])
                require(commit and ptr.read_bytes() == original, "Git 포인터 불일치")
                evidence[str(ptr)] = {
                    "commit": commit, "sha256": sha256_file(ptr),
                    "md5": read_yaml(ptr)["outs"][0]["md5"],
                }
                (dest / ptr.parent).mkdir(parents=True, exist_ok=True)
                shutil.copy2(ptr, dest / ptr)
        dvc(dest, "checkout")
        require(json.loads(dvc(dest, "status", "--json")) == {}, "독립 DVC 복원 실패")
        for name in ("person", "aihub101-ped", PAIRS["person"]):
            folder = FULL / name
            if name == "person" and folder.is_symlink():
                folder = OUT / "originals/person"
            require(tree(dest / FULL / name) == tree(folder), "가공본 복원 오류")
            config = Path("configs/data") / f"{name}.yaml"
            require(sha256_file(dest / config) == sha256_file(config), "학습 설정 복원 오류")
    return evidence


def main():
    registry = Registry.load()
    OUT.mkdir(mode=0o700, exist_ok=True)
    require(not (OUT / "journal.json").exists(), "이미 통합을 시작했습니다.")
    write_json(OUT / "dvc-before.json", verify_pointers())
    initial = sha256_file(REGISTRY)
    names = sources(FULL / "person")
    require(len(names) == len(set(names)) == 86181, "예상하지 못한 101 샘플 수")
    root = Path("data/raw")
    for alias, target in PAIRS.items():
        for name in (alias, target):
            folder = FULL / name
            require(
                resolve_image_root(folder).samefile(root) and names == sources(folder),
                "원본 경로 불일치",
            )
            require(registry.resolve(name).folder.samefile(folder), "등록 경로 불일치")
    files = [root / n for n in names]
    signature = stamps(files)

    def read(p):
        key = _stamp(p)
        return key, _image(p)

    checked = {}
    with ThreadPoolExecutor(4) as pool:
        for count, (key, value) in enumerate(pool.map(read, files), 1):
            checked[key] = value
            if count % 5000 == 0:
                print("대조", count, flush=True)
                (OUT / "checked.txt").write_text(str(count))
    results = {}
    for alias, target in PAIRS.items():
        a = registry.resolve(alias)
        b = registry.resolve(target)
        left = a.verify(checked=checked)
        right = b.verify(checked=checked)
        require(left == right and a.row["uid"] == b.row["uid"], "콘텐츠 불일치")
        results[alias] = {
            "target": target, "uid": b.row["uid"], "fingerprints": right["fingerprints"],
            "counts": right["counts"], "original_tree": tree(FULL / alias),
            "canonical_tree": tree(FULL / target),
        }
    require(signature == stamps(files) and sha256_file(REGISTRY) == initial, "검증 중 입력 변경")
    proof = {
        "pairs": results, "raw_stamp": signature, "raw_files": len(files),
        "registry_sha256": initial,
    }
    write_json(OUT / "before.json", proof)
    print(json.dumps(proof, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
