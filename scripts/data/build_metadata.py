"""평가용 이미지·객체 메타데이터 생성 진입점 (TASK-05)."""

import logging
import sys
from pathlib import Path

import hydra
from scripts._common import CONFIG_PATH, resolve_config

from data.metadata import build_metadata

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="build_metadata")
def main(cfg):
    config = resolve_config(cfg)
    try:
        build = build_metadata(
            Path(config["dataset_dir"]),
            Path(config["output_dir"]),
            raw_dir=Path(config["raw_dir"]),
            splits=config["splits"],
            enrich_raw_meta=bool(config["enrich_raw_meta"]),
            overwrite=bool(config["overwrite"]),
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
