"""110 검수표로 v3 학습 라벨을 생성한다."""

import logging
from pathlib import Path

import hydra
from scripts._common import CONFIG_PATH, command_line, exit_on_error, resolve_config

from data.execution import legacy_source
from data.review_train import build_reviewed

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="review_train")
def main(cfg):
    config = resolve_config(cfg)
    with exit_on_error(logger, "학습 라벨 보정 실패"):
        result = build_reviewed(
            legacy_source(config["source"], allow_path=True),
            Path(config["audit"]),
            Path(config["config_dir"]),
            command=command_line(),
        )
    logger.info("%s: %s", result["name"], result["summary"])


if __name__ == "__main__":
    main()
