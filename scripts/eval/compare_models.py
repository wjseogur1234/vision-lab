"""두 평가 Run을 동일 조건으로 비교하는 진입점 (TASK-02, 06, 07)."""

import logging
from pathlib import Path

import hydra
from scripts._common import EVAL_CONFIG_PATH, exit_on_error, resolve_config

from eval.comparison import compare_runs

logger = logging.getLogger(__name__)


class MissingRunError(ValueError):
    """비교할 평가 Run을 지정하지 않았다."""


@hydra.main(version_base=None, config_path=EVAL_CONFIG_PATH, config_name="compare")
def main(cfg):
    config = resolve_config(cfg)
    with exit_on_error(logger, "모델 비교 실패", usage_errors=(MissingRunError,)):
        if not config.get("run_a") or not config.get("run_b"):
            raise MissingRunError("run_a와 run_b를 모두 지정하세요.")
        compare_runs(
            Path(config["run_a"]),
            Path(config["run_b"]),
            dataset_dir=Path(config["dataset_dir"]),
            output_root=Path(config["output_root"]),
            max_improved=int(config["max_improved"]),
            max_degraded=int(config["max_degraded"]),
        )


if __name__ == "__main__":
    main()
