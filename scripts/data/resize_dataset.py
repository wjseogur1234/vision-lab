"""가공 데이터셋의 이미지를 줄여 새 데이터셋과 학습용 YAML을 만든다.

원본 데이터셋과 HDD의 원본 이미지는 바꾸지 않는다.
예: python scripts/data/resize_dataset.py --source detect-person-all --name detect-person-all-640
"""

import argparse
import logging
import sys
from pathlib import Path

from data.build_coco import write_config
from data.resize import resize_dataset

logger = logging.getLogger(__name__)
SPLITS = ["train", "val", "test"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="data/processed 아래 원본 데이터셋 이름")
    parser.add_argument("--name", required=True, help="새 데이터셋 이름")
    parser.add_argument("--max-side", type=int, default=640, help="긴 변의 최대 픽셀 수")
    parser.add_argument("--quality", type=int, default=95, help="JPEG 품질")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs/data"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")

    destination = args.output_dir / args.name
    config_path = args.config_dir / f"{args.name}.yaml"
    if config_path.exists() and not args.overwrite:
        logger.error("이미 있습니다: %s", config_path)
        sys.exit(1)
    try:
        resize_dataset(args.output_dir / args.source, destination, args.max_side, args.quality,
                       args.workers, overwrite=args.overwrite, command=" ".join(sys.argv))
    except (OSError, ValueError, KeyError) as error:
        logger.error("%s", error)
        sys.exit(1)
    write_config(config_path, destination, destination / "images", SPLITS, "person",
                 generator="scripts/data/resize_dataset.py")


if __name__ == "__main__":
    main()
