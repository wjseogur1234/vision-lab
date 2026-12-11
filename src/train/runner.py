import re
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile

import libreyolo
from libreyolo import LibreYOLO
from libreyolo.models.base import BaseModel
from libreyolo.training import TrainEpochEvent, TrainStartEvent
from libreyolo.utils.download import download_url_to_path
from libreyolo.utils.hf_hub import hf_url

BASELINE_DIR = Path("weights/baseline/v1")


class _TrainingCallback:
    def __init__(self, model, baseline_path: Path | None, on_start: Callable[[int], None] | None):
        self.model = model
        self.baseline_path = baseline_path
        self.on_start = on_start

    def on_train_start(self, event: TrainStartEvent) -> None:
        # LibreYOLO가 클래스 수 조정과 가중치 전이를 끝낸 시점이다.
        path = self.baseline_path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, suffix=".pt") as temp:
                self.model.save(temp.name)
                # 완전히 저장한 파일만 공개한다. 기존 기준 가중치는 보존한다.
                path.hardlink_to(temp.name)
        if self.on_start is not None:
            self.on_start(event.start_epoch)

    def on_train_epoch_end(self, event: TrainEpochEvent) -> None:
        weights_dir = Path(event.save_dir) / "weights"
        periodic = weights_dir / f"epoch_{event.epoch}.pt"
        if periodic.is_file():
            checkpoint_dir = weights_dir / "checkpoint"
            checkpoint_dir.mkdir(exist_ok=True)
            periodic.replace(checkpoint_dir / periodic.name)


def build_train_call(config: dict) -> tuple[Path, Path, dict]:
    """Hydra 학습 설정을 train()의 가중치, 데이터 YAML, 옵션으로 바꾼다."""
    weights = Path(config["model"]["weights"])
    # 이전 설정의 기준 가중치는 이동한 v1 폴더에서 읽는다.
    if weights.match("weights/baseline/*.pt") and not weights.exists():
        weights = weights.parent / "v1" / weights.name
    # 이전 실행 설정에 남은 중간 체크포인트 경로도 읽는다.
    if weights.parent.name == "weights" and re.fullmatch(r"epoch_[0-9]+\.pt", weights.name):
        archived = weights.parent / "checkpoint" / weights.name
        if not weights.exists() and archived.is_file():
            weights = archived
    data_yaml = Path(config["data_config_dir"]) / f"{config['data']}.yaml"
    options = {**config["train"], "seed": config["seed"]}
    return weights, data_yaml, options


def _download_missing_baseline(weights: Path) -> None:
    """공식 배포 파일을 모델 ID 경로에 내려받는다."""
    if weights.is_file() or not weights.parent.match(str(BASELINE_DIR)):
        return
    families = {
        "dfine": "LibreDFINE",
        "rfdetr": "LibreRFDETR",
        "yolo9": "LibreYOLO9",
        "yolox": "LibreYOLOX",
    }
    family, _, size = weights.stem.rpartition("-")
    if weights.suffix != ".pt" or family not in families:
        return
    if family == "rfdetr" and size in {"n", "s", "m", "l"}:
        # 공식 COCO 가중치의 주소를 구할 때 RF-DETR 학습 모듈을 불러오지 않는다.
        published = f"{families[family]}{size}"
        url = hf_url(f"LibreYOLO/{published}/resolve/main/{published}.pt")
        download_url_to_path(url, weights, verify=BaseModel.verify_downloaded_file)
        return
    model_class = getattr(libreyolo, families[family])
    filename = f"{model_class.FILENAME_PREFIX}{size}{model_class.WEIGHT_EXT}"
    url = model_class.get_download_url(filename)
    if url:
        download_url_to_path(url, weights, verify=model_class.verify_downloaded_file)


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
    _download_missing_baseline(weights)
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
