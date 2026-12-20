"""모델 추론 실행 진입점 (TASK-03).

모델 레지스트리에서 모델을 읽어 분할 전체를 배치 추론하고 evaluation/predictions.json과 profiling/latency.json을 저장한다.
"""

import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from scripts._common import INFERENCE_CONFIG_PATH, interrupt_on_sigterm, resolve_config

from workflows.detection import run_inference_job

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=INFERENCE_CONFIG_PATH, config_name="inference")
def main(cfg):
    config = resolve_config(cfg)
    config["overrides"] = list(HydraConfig.get().overrides.task)
    interrupt_on_sigterm()
    run_dir = run_inference_job(config, Path.cwd())
    logger.info("저장 경로: %s", run_dir)


if __name__ == "__main__":
    main()
