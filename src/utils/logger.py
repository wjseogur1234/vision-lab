"""루트 로거에 파일 핸들러를 붙이고 뗀다. 단계별 로그에 쓴다."""

import logging
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
KST = timezone(timedelta(hours=9))


class TimestampFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        return datetime.fromtimestamp(record.created, KST).isoformat(timespec="milliseconds")


def attach_file_handler(path: Path, *, exclude: Sequence[str] = ()) -> logging.FileHandler:
    """`path`에 이어 쓰는 핸들러를 루트 로거에 붙인다.

    `exclude`에 적은 로거와 그 하위 로거의 기록은 쓰지 않는다.
    """
    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    handler.setFormatter(TimestampFormatter(LOG_FORMAT))
    names = tuple(exclude)
    if names:
        handler.addFilter(
            lambda record: not any(
                record.name == name or record.name.startswith(f"{name}.") for name in names
            )
        )
    logging.getLogger().addHandler(handler)
    return handler


def detach_handler(handler: logging.Handler) -> None:
    logging.getLogger().removeHandler(handler)
    handler.close()
