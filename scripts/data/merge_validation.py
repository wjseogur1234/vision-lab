"""기존 3분할 데이터셋을 별도 train/val 버전으로 변환한다."""

import argparse
from pathlib import Path

from data.execution import legacy_source
from data.merge_validation import convert_dataset
from utils.dataset_paths import FOLDERS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=(*FOLDERS, "full"), help="기본값은 mini 표본이면 smoke, 나머지는 raw")
    parser.add_argument("datasets", nargs="+", help="data/processed 아래의 원본 이름")
    args = parser.parse_args()
    for name in args.datasets:
        try:
            source = legacy_source(name, args.scope)
        except ValueError as error:
            parser.error(str(error))
        summary = convert_dataset(
            source, Path("configs/data"), Path("configs/prep/splits")
        )
        print(name, summary, flush=True)


if __name__ == "__main__":
    main()
