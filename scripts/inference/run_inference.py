"""모델 추론 실행 진입점 (TASK-03).

모델 레지스트리에서 모델을 읽어 분할 전체를 배치 추론하고 predictions.jsonl과 latency.json을 저장한다.
"""

import logging
from pathlib import Path

import hydra
from omegaconf import OmegaConf
from scripts._common import INFERENCE_CONFIG_PATH, interrupt_on_sigterm, setup_logging

from evaluation import session
from inference.models import load as load_detector
from inference.pipeline import measure_latency, run_dataset_inference

logger = logging.getLogger(__name__)


def run_inference_job(config: dict, repo_dir: Path) -> Path:
    return session.run_inference_job(
        config,
        repo_dir,
        load_detector=load_detector,
        run_dataset=run_dataset_inference,
        measure_latency_fn=measure_latency,
    )


@hydra.main(version_base=None, config_path=INFERENCE_CONFIG_PATH, config_name="inference")
def main(cfg):
    config = OmegaConf.to_container(cfg, resolve=True)
    setup_logging(config["log_level"], config["log_levels"])
    interrupt_on_sigterm()
    run_dir = run_inference_job(config, Path.cwd())
    logger.info("저장 경로: %s", run_dir)


if __name__ == "__main__":
    main()
