from collections.abc import Callable
from pathlib import Path

from libreyolo import LibreYOLO
from libreyolo.training import TrainStartEvent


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
    kwargs.setdefault("exist_ok", bool(kwargs.get("resume", False)))
    return model.train(
        data=str(data_yaml),
        cache=False,
        loggers=loggers,
        **kwargs,
    )
