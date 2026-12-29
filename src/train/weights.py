"""학습 가중치 경로, 공식 배포 파일, 기준 가중치와 체크포인트를 관리한다."""

import re
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile

import libreyolo
from libreyolo.models.base import BaseModel
from libreyolo.utils.download import download_url_to_path
from libreyolo.utils.hf_hub import hf_url

from utils.file_io import read_yaml, sha256_file

# 과거 설정의 모델 이름을 LibreYOLO 공식 배포 파일명으로 변환한다.
_PUBLISHED = {
    "dfine-s": "LibreDFINEs.pt",
    "rfdetr-s": "LibreRFDETRs.pt",
    "yolo9-s": "LibreYOLO9s.pt",
    "yolo9-t": "LibreYOLO9t.pt",
    "yolox-s": "LibreYOLOXs.pt",
    "yolox-m": "LibreYOLOXm.pt",
}


def _saved_last(repo: Path, model: str) -> Path:
    """이전 50에폭 종료본은 학습 실행의 DVC 포인터와 대조한다."""
    candidates = []
    root = repo / "outputs/workspace/detect"
    if not root.is_dir():
        root = repo / "outputs/runs/detect"
    for pointer in root.glob("*/weights/last-epoch-0050.pt.dvc"):
        meta = read_yaml(pointer)["meta"]
        if meta["architecture"] == model and meta["role"] == "finetuned":
            candidates.append((pointer.with_suffix(""), meta["source"]["sha256"]))
    if not candidates:
        raise FileNotFoundError(f"{model}의 50에폭 종료본 포인터가 없습니다.")
    if len(candidates) > 1:
        raise ValueError(f"{model}의 종료본이 여러 개입니다. 학습 실행의 경로를 지정하세요.")
    path, digest = candidates[0]
    if sha256_file(path) != digest:
        raise ValueError(f"50에폭 종료본 해시 불일치: {path}")
    return path


def resolve_weights_path(weights: Path) -> Path:
    """기존 파일을 우선하고, 이관한 사전학습본과 학습 종료본을 구분한다."""
    if weights.exists():
        return weights
    if weights.parent.name == "checkpoints":
        migrated = weights.parent.parent / "weights" / weights.name
        if migrated.is_file():
            return migrated
    if weights.match("weights/finetuned-50ep/*.pt"):
        return _saved_last(weights.parents[2], weights.stem)
    if weights.match("weights/baseline/v2/*.pt"):
        return _saved_last(weights.parents[3], weights.stem)
    if weights.match("weights/baseline/*.pt"):
        legacy = weights.parent / "v1" / weights.name
        if legacy.is_file():
            return legacy
        weights = legacy
    if weights.match("weights/baseline/v1/*.pt"):
        weights = weights.parents[2] / "pretrained" / weights.name
    if weights.match("weights/pretrained/*.pt") and not weights.is_file():
        if filename := _PUBLISHED.get(weights.stem):
            return weights.parents[1] / filename
        raise FileNotFoundError(f"공식 배포 파일과 연결되지 않은 이전 가중치입니다: {weights}")
    # 이전 실행 설정에 남은 중간 체크포인트 경로도 읽는다.
    if weights.parent.name == "weights" and re.fullmatch(r"epoch_[0-9]+\.pt", weights.name):
        archived = weights.parent / "checkpoint" / weights.name
        if archived.is_file():
            weights = archived
    return weights


def save_baseline(path: Path, save: Callable[[str], object]) -> None:
    """완전히 저장한 파일만 공개한다. 기존 기준 가중치는 보존한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".pt") as temp:
        save(temp.name)
        path.hardlink_to(temp.name)


def archive_checkpoint(run_dir: Path, epoch: int, *, step: int | None = None) -> None:
    """실행의 weights 폴더 안에서 주기별 가중치 이름을 정렬 가능한 형태로 바꾼다."""
    periodic = run_dir / "weights" / f"epoch_{epoch}.pt"
    if periodic.is_file():
        if (run_dir / ".hydra").is_dir():
            name = f"model{step:06d}.pt" if step is not None else f"epoch-{epoch:04d}.pt"
            target = periodic.with_name(name)
            if target.exists():
                raise FileExistsError(target)
            periodic.rename(target)
            return
        directory = periodic.parent / "checkpoint"
        directory.mkdir(exist_ok=True)
        periodic.replace(directory / periodic.name)


def download_missing_baseline(weights: Path) -> None:
    """프로젝트 weights/의 공식 배포 파일만 자동으로 받는다."""
    if weights.is_file() or weights.parent.resolve() != Path("weights").resolve():
        return
    if weights.name not in _PUBLISHED.values():
        return
    # RF-DETR 공식 주소를 구할 때 학습 모듈을 불러오지 않는다.
    if weights.stem.startswith("LibreRFDETR"):
        url = hf_url(f"LibreYOLO/{weights.stem}/resolve/main/{weights.name}")
        download_url_to_path(url, weights, verify=BaseModel.verify_downloaded_file)
        return
    # 지원하는 배포 파일에서 끝 한 글자는 모델 크기다.
    model_class = getattr(libreyolo, weights.stem[:-1])
    url = model_class.get_download_url(weights.name)
    if url:
        download_url_to_path(url, weights, verify=model_class.verify_downloaded_file)
