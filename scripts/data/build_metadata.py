"""평가용 이미지·객체 메타데이터 생성 진입점 (TASK-05)."""

import logging
from pathlib import Path

import hydra
from scripts._common import CONFIG_PATH, command_line, exit_on_error, resolve_config

from data.execution import bind_config
from data.metadata import build_metadata

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="build_metadata")
def main(cfg):
    config = bind_config(resolve_config(cfg), Path.cwd())
    with exit_on_error(logger, "메타데이터 생성 실패"):
        build = build_metadata(
            Path(config["dataset_dir"]),
            Path(config["output_dir"]),
            raw_dir=Path(config["raw_dir"]),
            splits=config["splits"],
            enrich_raw_meta=bool(config["enrich_raw_meta"]),
            overwrite=bool(config["overwrite"]),
            command=command_line(),
        )

    logger.info(
        "메타데이터 요약: images=%d, objects=%d, raw_meta=%s",
        build["counts"]["total_images"],
        build["counts"]["total_objects"],
        build["raw_meta"],
    )


if __name__ == "__main__":
    main()
