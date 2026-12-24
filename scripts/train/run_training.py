import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from scripts._common import (
    TRAIN_CONFIG_PATH,
    configure_multiprocessing,
    interrupt_on_sigterm,
    resolve_config,
)

from data.execution import bind_training
from eval.plots import save_training_curves
from train.pipeline import run_training

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=TRAIN_CONFIG_PATH, config_name="train")
def main(cfg):
    config = resolve_config(cfg)
    interrupt_on_sigterm()
    configure_multiprocessing(config["workers_start"])
    hydra_config = HydraConfig.get()
    multirun = hydra_config.mode == RunMode.MULTIRUN
    result = run_training(
        config,
        list(hydra_config.overrides.task),
        Path.cwd(),
        sweep_id=Path(hydra_config.sweep.dir).name if multirun else None,
        hydra_job_num=hydra_config.job.num if multirun else None,
        save_curves=save_training_curves,
        bind_inputs=bind_training,
    )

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
