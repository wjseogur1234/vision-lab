"""scripts 진입점이 함께 쓰는 내부 코드. 실행 스크립트가 아니다."""

from .cli import (
    CONFIG_PATH,
    EVAL_CONFIG_PATH,
    INFERENCE_CONFIG_PATH,
    TRAIN_CONFIG_PATH,
    command_line,
    configure_multiprocessing,
    exit_on_error,
    interrupt_on_sigterm,
    prep_options,
    resolve_config,
    setup_logging,
)

__all__ = [
    "CONFIG_PATH",
    "EVAL_CONFIG_PATH",
    "INFERENCE_CONFIG_PATH",
    "TRAIN_CONFIG_PATH",
    "command_line",
    "configure_multiprocessing",
    "exit_on_error",
    "interrupt_on_sigterm",
    "prep_options",
    "resolve_config",
    "setup_logging",
]
