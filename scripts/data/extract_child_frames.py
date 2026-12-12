"""통합 분할 안의 K를 사용해 110 MP4에서 필요한 JPG만 추출한다."""

import argparse
from pathlib import Path

from workflows.preparation import extract_child_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split-plan", type=Path, default=Path("configs/prep/splits/detect-person-all.splits.yaml")
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    dest, count = extract_child_frames(**vars(args))
    print(f"{dest}: {count}장")


if __name__ == "__main__":
    main()
