"""통합 분할 안의 K를 사용해 110 MP4에서 필요한 JPG만 추출한다."""

import argparse
import logging
from pathlib import Path

from scripts._common import exit_on_error, setup_logging

from workflows.preparation import extract_child_frames

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split-plan", type=Path, default=Path("configs/prep/splits/detect-person-all.splits.yaml")
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/full"))
    args = parser.parse_args()
    setup_logging()

    with exit_on_error(logger, "프레임 추출 실패"):
        dest, count = extract_child_frames(**vars(args))
        logger.info("%s: %d장", dest, count)


if __name__ == "__main__":
    main()
