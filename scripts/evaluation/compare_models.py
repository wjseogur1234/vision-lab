"""두 평가 Run을 동일 조건으로 비교하는 진입점 (TASK-02, 06, 07)."""

from pathlib import Path

import hydra
from omegaconf import OmegaConf
from scripts._common import EVAL_CONFIG_PATH, setup_logging

from evaluation.session import compare_runs


@hydra.main(version_base=None, config_path=EVAL_CONFIG_PATH, config_name="compare")
def main(cfg):
    config = OmegaConf.to_container(cfg, resolve=True)
    setup_logging(config["log_level"], config["log_levels"])
    if not config.get("run_a") or not config.get("run_b"):
        raise ValueError("run_a와 run_b를 모두 지정하세요.")
    compare_runs(
        Path(config["run_a"]),
        Path(config["run_b"]),
        dataset_dir=Path(config["dataset_dir"]),
        output_root=Path(config["output_root"]),
        max_improved=int(config.get("max_improved", 10)),
        max_degraded=int(config.get("max_degraded", 10)),
    )


if __name__ == "__main__":
    main()
