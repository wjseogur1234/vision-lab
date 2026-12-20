"""학습 가중치 경로, 공식 배포 파일, 기준 가중치와 체크포인트를 관리한다."""

import re
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile

import libreyolo
from libreyolo.models.base import BaseModel
from libreyolo.utils.download import download_url_to_path
from libreyolo.utils.hf_hub import hf_url

PRETRAINED_DIR = Path("weights/pretrained")


def resolve_weights_path(weights: Path) -> Path:
    """이전 실행의 설정을 읽을 때는 기존 파일을 우선한다."""
    if not weights.exists():
        if weights.match("weights/baseline/v1/*.pt"):
            weights = weights.parents[2] / "pretrained" / weights.name
        elif weights.match("weights/baseline/*.pt"):
            legacy = weights.parent / "v1" / weights.name
            weights = legacy if legacy.is_file() else weights.parents[1] / "pretrained" / weights.name
    # 이전 실행 설정에 남은 중간 체크포인트 경로도 읽는다.
    if weights.parent.name == "weights" and re.fullmatch(r"epoch_[0-9]+\.pt", weights.name):
        archived = weights.parent / "checkpoint" / weights.name
        if not weights.exists() and archived.is_file():
            weights = archived
    return weights


def save_baseline(path: Path, save: Callable[[str], object]) -> None:
    """완전히 저장한 파일만 공개한다. 기존 기준 가중치는 보존한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".pt") as temp:
        save(temp.name)
        path.hardlink_to(temp.name)


def archive_checkpoint(run_dir: Path, epoch: int, *, step: int | None = None) -> None:
    """주기별 체크포인트만 하위 폴더로 옮긴다."""
    periodic = run_dir / "weights" / f"epoch_{epoch}.pt"
    if periodic.is_file():
        if (run_dir / "checkpoints").is_dir():
            name = f"model{step:06d}.pt" if step is not None else f"epoch-{epoch:04d}.pt"
            target = run_dir / "checkpoints" / name
            if target.exists():
                raise FileExistsError(target)
            periodic.rename(target)
            return
        directory = periodic.parent / "checkpoint"
        directory.mkdir(exist_ok=True)
        periodic.replace(directory / periodic.name)


def download_missing_baseline(weights: Path) -> None:
    """공식 배포 파일을 모델 ID 경로에 내려받는다."""
    if weights.is_file() or not weights.parent.match(str(PRETRAINED_DIR)):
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
