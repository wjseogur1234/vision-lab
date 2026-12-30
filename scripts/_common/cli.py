import logging
import signal
import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from utils.dataset_paths import FOLDERS, directory_for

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
    if "dataset_scope" in cfg:
        scope = directory_for(cfg.dataset_scope)
        if scope not in FOLDERS:
            raise ValueError("dataset_scope는 raw 또는 smoke여야 합니다.")
        if scope != cfg.dataset_scope:
            # 이전 프로필로 호출해도 경로 보간은 현재 폴더명을 사용한다.
            cfg = OmegaConf.merge(cfg, {"dataset_scope": scope})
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


def command_line() -> str:
    """실행 기록에 남길 명령줄 문자열을 만든다."""
    return " ".join(sys.argv)


@contextmanager
def exit_on_error(
    log: logging.Logger,
    prefix: str | None = None,
    *,
    errors: tuple[type[BaseException], ...] = (OSError, ValueError, KeyError),
    usage_errors: tuple[type[BaseException], ...] = (),
) -> Iterator[None]:
    """예상한 오류를 로그에 남기고 프로세스를 끝낸다.

    usage_errors는 종료 코드 2, errors는 종료 코드 1로 끝낸다.
    usage_errors를 먼저 잡으므로 errors의 하위 클래스여도 된다.
    그 밖의 예외는 그대로 올린다. KeyError는 키만으로는 원인을 알 수 없어
    오류가 난 위치를 함께 남긴다. 전체 traceback은 DEBUG 로그에 남긴다.
    """
    message = f"{prefix}: %s" if prefix else "%s"
    try:
        yield
    except usage_errors as error:
        log.error(message, error)
        log.debug("오류 상세", exc_info=True)
        sys.exit(2)
    except errors as error:
        log.error(message, _describe(error))
        log.debug("오류 상세", exc_info=True)
        sys.exit(1)


def _describe(error: BaseException) -> str:
    if not isinstance(error, KeyError) or error.__traceback__ is None:
        return str(error)
    frame = traceback.extract_tb(error.__traceback__)[-1]
    return f"키 없음 {error} ({Path(frame.filename).name}:{frame.lineno})"
