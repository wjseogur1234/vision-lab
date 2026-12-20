"""학습 인자를 준비하고 LibreYOLO의 학습과 콜백을 실행한다."""

from collections.abc import Callable
from pathlib import Path

import libreyolo
from libreyolo import LibreYOLO
from libreyolo.training import TrainEpochEvent, TrainStartEvent

from tracking.progress import sync_progress
from train.weights import (
    archive_checkpoint,
    download_missing_baseline,
    resolve_weights_path,
    save_baseline,
)


class _TrainingCallback:
    def __init__(self, model, baseline_path: Path | None, on_start: Callable[[int], None] | None):
        self.model = model
        self.baseline_path = baseline_path
        self.on_start = on_start

    def on_train_start(self, event: TrainStartEvent) -> None:
        # LibreYOLO가 클래스 수 조정과 가중치 전이를 끝낸 시점이다.
        if self.baseline_path is not None:
            save_baseline(self.baseline_path, self.model.save)
        if self.on_start is not None:
            self.on_start(event.start_epoch)

    def on_train_epoch_end(self, event: TrainEpochEvent) -> None:
        directory = Path(event.save_dir)
        archive_checkpoint(directory, event.epoch, step=getattr(event, "global_step", None))
        if (directory / ".hydra").is_dir():
            sync_progress(directory)


def build_train_call(
    config: dict, *, checkpoint: Path | None = None
) -> tuple[Path, Path, dict]:
    """Hydra 학습 설정을 train()의 가중치, 데이터 YAML, 옵션으로 바꾼다."""
    weights = checkpoint
    if weights is None:
        weights = resolve_weights_path(Path(config["model"]["weights"]))
    data_yaml = Path(config["data_config_dir"]) / f"{config['data']}.yaml"
    options = {**config["train"], "seed": config["seed"]}
    return weights, data_yaml, options


def _empty_model(model_class: str, size: str | None):
    if not size:
        raise ValueError("model_class를 쓸 때는 size도 지정하세요.")
    cls = getattr(libreyolo, model_class, None)
    if not isinstance(cls, type):
        raise TypeError(f"LibreYOLO 모델 클래스를 찾을 수 없습니다: {model_class}")
    return cls(None, size=size)


def train(
    weights: Path,
    data_yaml: Path,
    options: dict,
    loggers: list,
    *,
    on_start: Callable[[int], None] | None = None,
    model_class: str | None = None,
    size: str | None = None,
    baseline_path: Path | None = None,
) -> dict:
    """LibreYOLO 학습을 실행한다.

    model_class가 없으면 weights에서 모델을 읽는다.
    model_class가 있으면 빈 모델을 만들고 weights를 pretrained로 옮겨 받는다.
    """
    if weights.exists() and not weights.is_file():
        raise ValueError(f"가중치 경로가 파일이 아닙니다: {weights}")
    if "cache" in options:
        raise ValueError("cache 옵션은 지정할 수 없습니다. 항상 false로 고정합니다.")
    if "pretrained" in options:
        raise ValueError("pretrained 옵션은 지정할 수 없습니다. model_class로 정합니다.")
    if model_class is not None and options.get("resume"):
        raise ValueError("재개할 때는 model_class를 쓰지 않습니다. 체크포인트에서 읽습니다.")
    weights.parent.mkdir(parents=True, exist_ok=True)
    download_missing_baseline(weights)
    kwargs = dict(options)
    if model_class is None:
        model = LibreYOLO(str(weights))
    else:
        model = _empty_model(model_class, size)
        kwargs["pretrained"] = str(weights)
    callback = _TrainingCallback(model, baseline_path, on_start)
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
