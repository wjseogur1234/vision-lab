import re
from collections.abc import Callable
from pathlib import Path

from libreyolo import LibreYOLO
from libreyolo.training import TrainStartEvent

VERSION_SUFFIX = re.compile(r"^(?P<base>.+)-v(?P<number>\d+)$")


def free_run_name(project: Path, name: str) -> str:
    match = VERSION_SUFFIX.match(name)
    base, number = (match["base"], int(match["number"])) if match else (name, 1)
    candidate = name
    while (project / candidate).exists():
        number += 1
        candidate = f"{base}-v{number}"
    return candidate


class _TrainStartCallback:
    def __init__(self, on_start: Callable[[int], None]):
        self.on_start = on_start

    def on_train_start(self, event: TrainStartEvent) -> None:
        self.on_start(event.start_epoch)


def train(
    weights: Path,
    data_yaml: Path,
    options: dict,
    loggers: list,
    *,
    on_start: Callable[[int], None] | None = None,
) -> dict:
    if weights.exists() and not weights.is_file():
        raise ValueError(f"가중치 경로가 파일이 아닙니다: {weights}")
    if "cache" in options:
        raise ValueError("cache 옵션은 지정할 수 없습니다. 항상 false로 고정합니다.")
    weights.parent.mkdir(parents=True, exist_ok=True)
    model = LibreYOLO(str(weights))
    kwargs = dict(options)
    if on_start is not None:
        callback = _TrainStartCallback(on_start)
        previous = kwargs.get("callbacks")
        if previous is None:
            kwargs["callbacks"] = [callback]
        elif isinstance(previous, (list, tuple)):
            kwargs["callbacks"] = [*previous, callback]
        else:
            kwargs["callbacks"] = [previous, callback]
    resume = bool(kwargs.get("resume", False))
    return model.train(
        data=str(data_yaml),
        cache=False,
        exist_ok=resume,
        loggers=loggers,
        **kwargs,
    )
