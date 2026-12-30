import logging
import os
import signal
import sys
from importlib import import_module
from pathlib import Path

import pytest
from omegaconf import OmegaConf


@pytest.fixture
def common(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return import_module("_common")


def test_sigterm_becomes_keyboard_interrupt(common):
    previous = signal.getsignal(signal.SIGTERM)
    try:
        common.interrupt_on_sigterm()
        with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
            os.kill(os.getpid(), signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_resolved_config_keeps_logging_but_prep_options_only_pass_job_values(common):
    cfg = OmegaConf.create(
        {
            "log_level": "INFO",
            "log_levels": ["INFO", "WARNING"],
            "name": "people",
            "manifest": "input/${name}.csv",
            "split_plan": {"splits": {"val": ["A"]}},
        }
    )
    config = common.resolve_config(cfg)
    assert config["log_level"] == "INFO"
    assert config["manifest"] == "input/people.csv"
    assert isinstance(config["split_plan"]["splits"]["val"], list)

    options = common.prep_options(cfg, paths=("manifest",))
    assert options == {
        "name": "people",
        "manifest": Path("input/people.csv"),
        "split_plan": {"splits": {"val": ["A"]}},
    }
    cfg.log_level = "ERROR"
    with pytest.raises(ValueError, match="log_level"):
        common.resolve_config(cfg)


@pytest.mark.parametrize(("scope", "folder"), [("raw", "raw"), ("full", "raw"), ("smoke", "smoke")])
def test_resolve_dataset_scope_before_interpolation(common, scope, folder):
    cfg = OmegaConf.create({
        "log_level": "INFO",
        "log_levels": ["INFO"],
        "dataset_scope": scope,
        "dataset_dir": "data/processed/${dataset_scope}/people",
    })
    config = common.resolve_config(cfg)
    assert config["dataset_scope"] == folder
    assert config["dataset_dir"] == f"data/processed/{folder}/people"
    assert cfg.dataset_scope == scope
    cfg.dataset_scope = "catalog"
    with pytest.raises(ValueError, match="dataset_scope"):
        common.resolve_config(cfg)


class UsageError(ValueError):
    pass


def test_exit_on_error_logs_and_exits_with_code_by_error_kind(common, caplog):
    log = logging.getLogger("test_common")

    with pytest.raises(SystemExit) as exited, common.exit_on_error(log, "작업 실패"):
        raise ValueError("bad value")
    assert exited.value.code == 1
    assert caplog.records[-1].getMessage() == "작업 실패: bad value"

    # KeyError는 키만으로는 원인을 알 수 없어 위치를 함께 남긴다.
    with (
        caplog.at_level(logging.DEBUG, logger="test_common"),
        pytest.raises(SystemExit) as exited,
        common.exit_on_error(log, "작업 실패"),
    ):
        raise KeyError("missing")
    assert exited.value.code == 1
    error, detail = caplog.records[-2:]
    assert error.getMessage().startswith("작업 실패: 키 없음 'missing' (test_common.py:")
    assert detail.levelno == logging.DEBUG
    assert detail.exc_info[0] is KeyError

    # 사용법 오류는 errors의 하위 클래스여도 먼저 잡혀 2로 끝난다.
    with pytest.raises(SystemExit) as exited, common.exit_on_error(
        log, usage_errors=(UsageError,)
    ):
        raise UsageError("bad option")
    assert exited.value.code == 2
    assert caplog.records[-1].getMessage() == "bad option"


def test_exit_on_error_passes_unexpected_errors_through(common):
    log = logging.getLogger("test_common")
    with pytest.raises(OSError), common.exit_on_error(log, errors=(ValueError,)):
        raise OSError("disk")
    with common.exit_on_error(log):
        pass


def test_command_line_joins_argv(common, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["scripts/data/build_coco.py", "name=people"])
    assert common.command_line() == "scripts/data/build_coco.py name=people"
