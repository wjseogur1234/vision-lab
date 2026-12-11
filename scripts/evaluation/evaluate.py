"""정량·Slice·정성 평가 및 MLflow 기록 실행 진입점 (TASK-02, 04, 06, 07, 08)."""

from pathlib import Path

import hydra
from omegaconf import OmegaConf
from scripts._common import EVAL_CONFIG_PATH, interrupt_on_sigterm, setup_logging
from scripts.inference.run_inference import run_inference_job

from evaluation import session


def run_evaluation_job(config: dict, repo_dir: Path) -> Path:
    return session.run_evaluation_job(config, repo_dir, run_inference=run_inference_job)


@hydra.main(version_base=None, config_path=EVAL_CONFIG_PATH, config_name="evaluate")
def main(cfg):
    config = OmegaConf.to_container(cfg, resolve=True)
    setup_logging(config["log_level"], config["log_levels"])
    interrupt_on_sigterm()
    run_evaluation_job(config, Path.cwd())


if __name__ == "__main__":
    main()
