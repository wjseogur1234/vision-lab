import logging
import signal
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

CONFIG_PATH = "../../configs/prep"
TRAIN_CONFIG_PATH = "../../configs/train"
INFERENCE_CONFIG_PATH = "../../configs/infer"
EVAL_CONFIG_PATH = "../../configs/eval"

logger = logging.getLogger(__name__)


def interrupt_on_sigterm() -> None:
    """SIGTERM을 KeyboardInterrupt로 바꾼다.

    `docker stop`은 SIGTERM을 보낸다. 기본 동작은 except와 finally 없이 끝난다.
    그러면 실행 기록과 MLflow Run이 running으로 남는다.
    컨테이너의 PID 1은 handler가 없으면 SIGTERM을 무시한다.
    """

    def handle(signum, frame):
        raise KeyboardInterrupt(signal.Signals(signum).name)

    signal.signal(signal.SIGTERM, handle)


def configure_multiprocessing(method: str) -> None:
    # torch를 쓰는 스크립트만 부른다. 전처리 스크립트가 torch를 읽지 않게 안에서 import한다.
    import torch.multiprocessing as mp

    current = mp.get_start_method(allow_none=True)
    if current is None:
        mp.set_start_method(method)
    elif current != method:
        logger.warning("multiprocessing 시작 방식이 이미 %s로 고정돼 있습니다.", current)


def setup_logging(level="INFO", levels=None):
    if levels is not None and level not in levels:
        raise ValueError(f"log_level은 {levels} 중 하나여야 합니다: {level}")
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def resolve_config(cfg: DictConfig) -> dict:
    """보간을 마친 설정으로 로그를 초기화한다. 실행 기록에 쓸 설정은 보존한다."""
    config = OmegaConf.to_container(cfg, resolve=True)
    setup_logging(config["log_level"], config["log_levels"])
    return config


def prep_options(cfg: DictConfig, *, paths: tuple[str, ...]) -> dict:
    """전처리 함수에 전달할 인자를 만든다."""
    options = resolve_config(cfg)
    del options["log_level"], options["log_levels"]
    for key in paths:
        options[key] = Path(options[key])
    return options
