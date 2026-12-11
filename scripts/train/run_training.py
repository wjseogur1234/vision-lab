import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from omegaconf import OmegaConf
from scripts._common import (
    TRAIN_CONFIG_PATH,
    configure_multiprocessing,
    interrupt_on_sigterm,
    setup_logging,
)

from train import session

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=TRAIN_CONFIG_PATH, config_name="train")
def main(cfg):
    config = OmegaConf.to_container(cfg, resolve=True)
    setup_logging(config["log_level"], config["log_levels"])
    interrupt_on_sigterm()
    configure_multiprocessing(config["workers_start"])
    hydra_config = HydraConfig.get()
    overrides = list(hydra_config.overrides.task)
    if config["resume"] is None:
        sweep_id = None
        job_num = None
        if hydra_config.mode == RunMode.MULTIRUN:
            sweep_id = Path(hydra_config.sweep.dir).name
            job_num = hydra_config.job.num
        result = session.run_new(
            config, overrides, Path.cwd(), sweep_id=sweep_id, hydra_job_num=job_num
        )
    else:
        result = session.run_resume(config["resume"], overrides, Path.cwd())

    if result.get("epoch_metrics") == []:
        logger.info("학습 0에폭 완료. 실행 기록: %s/run.json", result["save_dir"])
        return

    logger.info(
        "학습 완료: best_epoch=%s, best_mAP50=%.4f, best_mAP50_95=%.4f",
        result.get("best_epoch"),
        result.get("best_mAP50") or 0.0,
        result.get("best_mAP50_95") or 0.0,
    )
    logger.info("저장 경로: %s", result.get("save_dir"))
    logger.info("최고 가중치: %s", result.get("best_checkpoint"))


if __name__ == "__main__":
    main()
