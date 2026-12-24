"""두 평가 Run을 동일 조건으로 비교하는 진입점 (TASK-02, 06, 07)."""

import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from scripts._common import EVAL_CONFIG_PATH, exit_on_error, resolve_config

from data.execution import bind_config
from eval.comparison import compare_runs

logger = logging.getLogger(__name__)


class MissingRunError(ValueError):
    """비교할 평가 Run을 지정하지 않았다."""


@hydra.main(version_base=None, config_path=EVAL_CONFIG_PATH, config_name="compare")
def main(cfg):
    config = resolve_config(cfg)
    with exit_on_error(logger, "모델 비교 실패", usage_errors=(MissingRunError,)):
        if any(OmegaConf.is_missing(cfg, key) or not config.get(key) for key in ("run_a", "run_b")):
            raise MissingRunError("run_a와 run_b를 모두 지정하세요.")
        if (config["task"], config["kind"]) != ("detect", "compare"):
            raise ValueError("이 명령은 detect 작업의 compare 실행만 지원합니다.")
        comparison = config["comparison"]
        overrides = list(HydraConfig.get().overrides.task)
        if not any(x.startswith("dataset.dir=") for x in overrides) or any(
            x.startswith("dataset.ref=") for x in overrides
        ):
            resolved = bind_config({
                "dataset": config["dataset"]["ref"], "dataset_dir": config["dataset"]["dir"],
                "dataset_scope": "full",
            }, Path.cwd())
            config["dataset"]["dir"] = resolved["dataset_dir"]
        if (comparison["aggregate_metric"], comparison["sample_metric"]) != ("map50_95", "f1"):
            raise ValueError("탐지 비교는 전체 map50_95와 이미지별 f1을 지원합니다.")
        compare_runs(
            Path(config["run_a"]),
            Path(config["run_b"]),
            dataset_dir=Path(config["dataset"]["dir"]),
            split=config["dataset"]["split"],
            output_root=Path(config["output_root"]),
            max_improved=int(comparison["max_improved"]),
            max_degraded=int(comparison["max_degraded"]),
            conf_fixed=float(config["evaluation"]["confidence_threshold"]),
            iou_match=float(config["evaluation"]["iou_threshold"]),
            config=config,
            overrides=overrides,
        )


if __name__ == "__main__":
    main()
