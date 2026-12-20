"""정량·Slice·정성 평가 및 MLflow 기록 실행 진입점 (TASK-02, 04, 06, 07, 08)."""

from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from scripts._common import EVAL_CONFIG_PATH, interrupt_on_sigterm, resolve_config

from workflows.detection import run_evaluation_job


@hydra.main(version_base=None, config_path=EVAL_CONFIG_PATH, config_name="evaluate")
def main(cfg):
    config = resolve_config(cfg)
    config["overrides"] = list(HydraConfig.get().overrides.task)
    interrupt_on_sigterm()
    run_evaluation_job(config, Path.cwd())


if __name__ == "__main__":
    main()
