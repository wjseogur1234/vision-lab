"""UID, 릴리스, 기존 이름 또는 실행 ID로 원래 실행과 보고서를 찾는다."""

import argparse
import json

from data.registry import Registry
from tracking.run_inputs import find

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("--profile", choices=("full", "smoke"))
    args = parser.parse_args()
    for entry in find(Registry.load(), args.reference, profile=args.profile):
        print(json.dumps(entry, ensure_ascii=False))
