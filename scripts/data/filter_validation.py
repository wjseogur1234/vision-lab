"""기존 2분할의 검증셋에서 학습 영상과 연결된 촬영 묶음을 제외한다."""

import logging
from pathlib import Path

import hydra
from scripts._common import CONFIG_PATH, command_line, exit_on_error, resolve_config

from data.execution import bind_config, legacy_source
from data.filter_validation import filter_dataset

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="filter_validation")
def main(cfg):
    config = bind_config(resolve_config(cfg), Path.cwd(), field="source")
    with exit_on_error(logger, "검증셋 생성 실패"):
        result = filter_dataset(
            legacy_source(config["source"], allow_path=True),
            Path(config["config_dir"]),
            Path(config["policy"]),
            command=command_line(),
        )
    logger.info("%s: %s", result["name"], result["summary"])


if __name__ == "__main__":
    main()
