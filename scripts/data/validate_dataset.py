"""가공 데이터셋 품질 검증 진입점 (TASK-01)."""

import logging
from pathlib import Path

import hydra
from scripts._common import CONFIG_PATH, exit_on_error, resolve_config

from data.execution import bind_config
from data.validate import validate_dataset

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="validate_dataset")
def main(cfg):
    config = bind_config(resolve_config(cfg), Path.cwd())
    with exit_on_error(logger, "데이터 검증 실패"):
        report = validate_dataset(
            Path(config["dataset_dir"]),
            Path(config["output_dir"]),
            splits=config["splits"],
            overwrite=bool(config["overwrite"]),
            check_image_decode=bool(config["check_image_decode"]),
            check_content_duplicates=bool(config["check_content_duplicates"]),
            workers=int(config["workers"]),
        )

    checks = report["checks"]
    logger.info(
        "검증 요약: images=%d, total_issues=%d, passed_critical=%s",
        checks["images_checked"],
        checks["total_issues"],
        checks["passed_critical"],
    )


if __name__ == "__main__":
    main()
