"""평가용 이미지·객체 메타데이터 생성 진입점 (TASK-05)."""

import logging
import sys
from pathlib import Path

import hydra
from scripts._common import CONFIG_PATH, setup_logging, to_args

from data.metadata import build_metadata

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="build_metadata")
def main(cfg):
    args = to_args(cfg, paths=("dataset_dir", "output_dir", "raw_dir"))
    setup_logging(args.log_level, args.log_levels)
    try:
        build = build_metadata(
            Path(args.dataset_dir),
            Path(args.output_dir),
            raw_dir=Path(args.raw_dir),
            splits=args.splits,
            enrich_raw_meta=bool(args.enrich_raw_meta),
            overwrite=bool(args.overwrite),
            command=" ".join(sys.argv),
        )
    except (OSError, ValueError, KeyError) as error:
        logger.error("메타데이터 생성 실패: %s", error)
        sys.exit(1)

    logger.info(
        "메타데이터 요약: images=%d, objects=%d, raw_meta=%s",
        build["counts"]["total_images"],
        build["counts"]["total_objects"],
        build["raw_meta"],
    )


if __name__ == "__main__":
    main()
