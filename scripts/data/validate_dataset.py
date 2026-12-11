"""가공 데이터셋 품질 검증 진입점 (TASK-01)."""

import logging
import sys
from pathlib import Path

import hydra
from scripts._common import CONFIG_PATH, setup_logging, to_args

from data.validate import validate_dataset

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="validate_dataset")
def main(cfg):
    args = to_args(cfg, paths=("dataset_dir", "output_dir"))
    setup_logging(args.log_level, args.log_levels)
    try:
        report = validate_dataset(
            Path(args.dataset_dir),
            Path(args.output_dir),
            splits=args.splits,
            sample_count=int(args.sample_count),
            seed=int(args.seed),
            overwrite=bool(args.overwrite),
            check_image_decode=bool(args.check_image_decode),
            check_content_duplicates=bool(args.check_content_duplicates),
            workers=int(args.workers),
        )
    except (OSError, ValueError, KeyError) as error:
        logger.error("데이터 검증 실패: %s", error)
        sys.exit(1)

    checks = report["checks"]
    logger.info(
        "검증 요약: images=%d, total_issues=%d, passed_critical=%s",
        checks["images_checked"],
        checks["total_issues"],
        checks["passed_critical"],
    )


if __name__ == "__main__":
    main()
