import os
import signal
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
