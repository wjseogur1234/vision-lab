import logging
import sys
from pathlib import Path

import hydra
import torch.multiprocessing as mp
from omegaconf import OmegaConf

from _common import TRAIN_CONFIG_PATH, setup_logging, to_args
from training.checks import check_dataset
from training.provenance import collect
from training.runner import free_run_name, train
from training.tracking import make_loggers

logger = logging.getLogger(__name__)


def configure_multiprocessing(method: str) -> None:
    current = mp.get_start_method(allow_none=True)
    if current is None:
        mp.set_start_method(method)
    elif current != method:
        logger.warning("multiprocessing 시작 방식이 이미 %s로 고정돼 있습니다.", current)


@hydra.main(version_base=None, config_path=TRAIN_CONFIG_PATH, config_name="train")
def main(cfg):
    args = to_args(cfg, paths=("data_config_dir", "raw_dir", "project"))
    setup_logging(args.log_level, args.log_levels)
    configure_multiprocessing(args.workers_start)

    data_yaml = args.data_config_dir / f"{args.data}.yaml"
    weights = Path(args.model["weights"])
    try:
        dataset_dir = check_dataset(data_yaml, args.raw_dir)
        tags = collect(dataset_dir, Path.cwd())
        tags["model"] = str(args.model["id"])
        tags["purpose"] = str(args.purpose)

        if args.resume:
            run_name = args.name
        else:
            run_name = free_run_name(args.project, args.name)
            if run_name != args.name:
                logger.warning("run 이름 %s이 이미 있어 %s로 실행합니다.", args.name, run_name)

        tracking = dict(args.tracking)
        loggers = make_loggers(
            kind=tracking["kind"],
            experiment=tracking.get("experiment"),
            run_name=run_name,
            tags=tags,
            options=tracking,
            config=(
                OmegaConf.to_container(cfg, resolve=True)
                if tracking["kind"] == "mlflow" and tracking.get("log_config", True)
                else None
            ),
        )
        options = {
            **args.train,
            "seed": args.seed,
            "project": args.project.as_posix(),
            "name": run_name,
            "resume": args.resume,
        }
        logger.info("학습 시작: run=%s, model=%s, data=%s", run_name, args.model["id"], args.data)
        result = train(weights, data_yaml, options, loggers)
    except (OSError, ValueError, KeyError) as error:
        logger.error("%s", error)
        sys.exit(1)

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
