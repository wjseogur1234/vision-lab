import logging
from pathlib import Path

from utils.logger import attach_file_handler, detach_handler


def test_file_handler_excludes_loggers_and_appends_without_leaking(tmp_path: Path):
    path = tmp_path / "execution.log"
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    for message in ["신규 학습", "학습 재개"]:
        handler = attach_file_handler(path, exclude=("libreyolo",))
        try:
            logging.getLogger("train.runner").warning(message)
            logging.getLogger("libreyolo").warning("학습기 로그")
            logging.getLogger("libreyolo.training").warning("에폭 로그")
            logging.getLogger("libreyolox").warning("이름이 비슷한 다른 로거")
        finally:
            detach_handler(handler)
        assert root.handlers == original_handlers

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert lines[0].endswith("train.runner: 신규 학습")
    assert lines[1].endswith("libreyolox: 이름이 비슷한 다른 로거")
    assert lines[2].endswith("train.runner: 학습 재개")


def test_file_handler_without_exclude_keeps_all_loggers(tmp_path: Path):
    path = tmp_path / "execution.log"
    handler = attach_file_handler(path)
    try:
        logging.getLogger("libreyolo").warning("학습기 로그")
    finally:
        detach_handler(handler)

    assert path.read_text(encoding="utf-8").rstrip().endswith("libreyolo: 학습기 로그")
