"""UID, 릴리스, 기존 이름 또는 실행 ID로 원래 실행과 보고서를 찾는다."""

import argparse
import json
from pathlib import Path

from data.registry import Registry
from tracking.run_inputs import find
from utils.dataset_paths import profile_for, recorded_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("--profile", choices=("raw", "full", "smoke"))
    args = parser.parse_args()
    root = Path.cwd()
    for entry in find(Registry.load(root), args.reference, profile=profile_for(args.profile)):
        folder = recorded_path(entry["original_path"], root)
        current = str(folder.resolve().relative_to(root)) if folder.is_dir() else None
        print(json.dumps({**entry, "current_path": current}, ensure_ascii=False))
