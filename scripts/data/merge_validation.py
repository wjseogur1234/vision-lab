"""기존 3분할 데이터셋을 별도 train/val 버전으로 변환한다."""

import argparse
from pathlib import Path

from data.merge_validation import convert_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", help="data/processed 아래의 원본 이름")
    args = parser.parse_args()
    for name in args.datasets:
        if name != Path(name).name or name in ("", ".."):
            parser.error(f"잘못된 데이터셋 이름: {name}")
        summary = convert_dataset(
            Path("data/processed") / name, Path("configs/data"), Path("configs/prep/splits")
        )
        print(name, summary, flush=True)


if __name__ == "__main__":
    main()
