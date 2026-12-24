"""Git에 저장한 포인터의 실제 바이트를 확인한 뒤 외부 레지스트리에 커밋을 기록한다."""

import hashlib
import subprocess
from pathlib import Path

from src.migrations.dataset_identity.batches import HEAD, atomic_text, csv_text, dump, require
from src.migrations.dataset_identity.plan import STATE, git

from data.registry import REGISTRY, Registry
from utils.file_io import read_yaml, sha256_file


def main():
    doc = read_yaml(REGISTRY)
    evidence = []
    for row in doc["releases"]:
        if not row.get("original_pointer"):
            continue
        pointer = row["dvc_pointer"]
        config = Path("configs/data") / (row["canonical_name"] + ".yaml.dvc")
        for name in [pointer] + ([str(config)] if config.is_file() else []):
            commit = git("log", "-1", "--format=%H", "--", name)
            require(commit and git("merge-base", HEAD, commit) == HEAD, "포인터 커밋 확인 실패")
            raw = subprocess.check_output(["git", "show", f"{commit}:{name}"])
            sha = hashlib.sha256(raw).hexdigest()
            require(sha == sha256_file(Path(name)), "포인터 바이트 불일치")
            if name == pointer:
                require(sha == row["pointer_sha256"], "이동 후 포인터 변경")
                require(row["pointer_commit"] in (None, commit), "이전 커밋 덮어쓰기 거부")
                row["pointer_commit"] = commit
            evidence.append({"uid": row["uid"], "pointer": name, "commit": commit, "sha256": sha})
    require(len(evidence) == 10, "신규 포인터 누락")
    registry = Registry(doc["releases"], Path.cwd())
    for entry in registry.rows:
        registry.resolve(entry["uid"])
    atomic_text(STATE / "pointer-revisions.csv", csv_text(evidence))
    atomic_text(REGISTRY, dump(doc))
    print("커밋과 대조한 포인터", len(evidence))


if __name__ == "__main__":
    main()
