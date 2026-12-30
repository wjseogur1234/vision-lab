"""가공 데이터셋의 이미지를 줄여 새 데이터셋과 학습용 YAML을 만든다.

원본 데이터셋과 HDD의 원본 이미지는 바꾸지 않는다.
예: python scripts/data/resize_dataset.py --source detect-person-all-2split --name detect-person-all-640-2split
"""

import argparse
import logging
from pathlib import Path

from scripts._common import command_line, exit_on_error, setup_logging

from data.registry import select_dataset
from utils.dataset_paths import FOLDERS, dataset_scope
from workflows.preparation import resize_dataset

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="data/processed 아래 원본 데이터셋 이름")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--name", help="기존 방식으로 생성할 이름")
    target.add_argument("--release", type=int, help="신규 구성의 양의 정수 릴리스")
    parser.add_argument("--max-side", type=int, default=640, help="긴 변의 최대 픽셀 수")
    parser.add_argument("--quality", type=int, default=95, help="JPEG 품질")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--scope", choices=(*FOLDERS, "full"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--config-dir", type=Path, default=Path("configs/data"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    scope = vars(args).pop("scope")
    setup_logging()
    with exit_on_error(logger):
        if args.name:
            dataset_scope(args.name)
        source = select_dataset(args.source, profile=scope).folder
        args.source = source.name
        if args.output_dir is None:
            args.output_dir = source.parent
        resize_dataset(**vars(args), command=command_line())


if __name__ == "__main__":
    main()
