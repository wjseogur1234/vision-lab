import logging
from pathlib import Path

from training import runlog


def test_execution_log_filters_libreyolo_and_appends_without_leaking(tmp_path: Path):
    path = tmp_path / "execution.log"
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    for message in ["신규 학습", "학습 재개"]:
        handler = runlog.attach(path)
        try:
            logging.getLogger("training.runner").warning(message)
            logging.getLogger("libreyolo").warning("학습기 로그")
            logging.getLogger("libreyolo.training").warning("에폭 로그")
        finally:
            runlog.detach(handler)
        assert root.handlers == original_handlers

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[0].endswith("training.runner: 신규 학습")
    assert lines[1].endswith("training.runner: 학습 재개")
