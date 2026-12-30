"""데이터, 가중치와 코드의 출처를 수집한다."""

import hashlib
import logging
import re
import subprocess
from importlib.metadata import version
from pathlib import Path

import yaml

from tracking.rundir import read_record
from utils.dataset_paths import recorded_path
from utils.file_io import read_yaml, sha256_file

logger = logging.getLogger(__name__)


def _run_git(repo_dir: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def libreyolo_version() -> str:
    return version("libreyolo")


def torch_version() -> str:
    """설치된 torch 버전. torch를 불러오지 않고 패키지 정보만 읽는다."""
    return version("torch")


def file_sha256(path: Path) -> str | None:
    """파일의 SHA-256. 파일이 없거나 폴더면 `None`이다."""
    try:
        return sha256_file(path)
    except (FileNotFoundError, IsADirectoryError):
        return None


def short_sha256(path: Path) -> str:
    """기록용 SHA-256 앞 12자리. 파일이 없거나 폴더면 빈 문자열이다."""
    return (file_sha256(path) or "")[:12]


def source_run_id(weights: Path) -> str | None:
    """실행의 weights/ 또는 weights/checkpoint/에서 출처 run_id를 찾는다."""
    folder = weights.parent
    if folder.name == "checkpoint":
        folder = folder.parent
    if folder.name not in {"weights", "checkpoints"}:
        return None
    record_path = folder.parent / "run.json"
    if not record_path.is_file() and not (folder.parent / "metadata/run.json").is_file():
        return None
    try:
        record = read_record(folder.parent)
    except (OSError, ValueError) as error:
        logger.warning("가중치 출처의 실행 기록을 읽을 수 없습니다: %s", error)
        return None
    except TypeError:
        logger.warning("가중치 출처의 실행 기록이 JSON 객체가 아닙니다: %s", record_path)
        return None
    return record.get("run_id") or None


def _shared_two_split(folder: Path) -> bool:
    """물리 이동 후에도 공유 이미지의 두 분할은 종전 계산 방식을 유지한다."""
    try:
        metadata = read_yaml(folder / "metadata.yaml")
        release = folder / "release.yaml"
        spec = read_yaml(release) if release.is_file() else {}
    except (OSError, UnicodeError, yaml.YAMLError):
        return False
    if not isinstance(metadata, dict) or not isinstance(spec, dict):
        return False
    if (folder / "annotations/test.json").exists():
        return False
    if spec:
        shared = spec.get("shared_images") is True
    else:
        shared = bool(metadata.get("parent_dataset")) and (
            metadata.get("image_root") == "data/raw" or (folder / "images").is_symlink()
        )
    return bool(shared and metadata.get("image_root")
                and set(metadata.get("summary") or {}) == {"train", "val"})


def dataset_hash_source(dataset_dir: Path) -> tuple[str, str]:
    # 호환 링크 옆의 포인터는 과거 복원용이다. 새 실행은 실제 폴더의 객체를 기록한다.
    if dataset_dir.is_symlink():
        dataset_dir = dataset_dir.resolve(strict=True)
    pointer = dataset_dir.parent / f"{dataset_dir.name}.dvc"
    if not pointer.exists() and not pointer.is_symlink() and (
        re.search(r"-2split(?:-v[0-9]+)?$", dataset_dir.name) or _shared_two_split(dataset_dir)
    ):
        # 원본 이미지 폴더를 공유하는 2분할 버전은 라벨과 manifest로 구분한다.
        digest = hashlib.sha256()
        for name in ("annotations/train.json", "annotations/val.json", "manifest.csv"):
            value = file_sha256(dataset_dir / name)
            if value is None:
                return "unknown", "missing-input"
            digest.update(value.encode())
        return digest.hexdigest()[:12], "train-val-manifest"
    try:
        document = read_yaml(pointer)
    except (OSError, UnicodeError, yaml.YAMLError):
        return "unknown", "invalid-pointer" if pointer.is_symlink() or pointer.exists() else "none"
    outputs = document.get("outs") if isinstance(document, dict) else None
    if not isinstance(outputs, list) or not outputs or not isinstance(outputs[0], dict):
        return "unknown", "invalid-pointer"
    md5 = outputs[0].get("md5")
    if isinstance(md5, str) and re.fullmatch(r"[0-9a-fA-F]{32}(?:\.dir)?", md5):
        return md5[:12], "dvc-md5"
    return "unknown", "invalid-pointer"


def _dataset_hash(dataset_dir: Path) -> str:
    return dataset_hash_source(dataset_dir)[0]


def _split_hash(splits_file: str, repo_dir: Path) -> str | None:
    path = Path(splits_file)
    digest = file_sha256(recorded_path(path, repo_dir))
    if digest is None and path.parent == Path("configs/data") and path.name.endswith(".splits.yaml"):
        digest = file_sha256(repo_dir / "configs/prep/splits" / path.name)
    return digest


def _dvc_reference(folder: Path, repo: Path) -> dict:
    pointer = folder.with_name(folder.name + ".dvc")
    if not pointer.is_file():
        return {"tracked": False}
    ref = (read_yaml(pointer) or {})["outs"][0]
    if not pointer.resolve().is_relative_to(repo.resolve()):
        return {"tracked": False}
    path = pointer.resolve().relative_to(repo.resolve()).as_posix()
    algorithm = ref.get("hash", "md5")
    return {
        "tracked": True,
        "metadata_path": path,
        "metadata_sha256": file_sha256(pointer),
        "git_revision": _run_git(repo, "log", "-1", "--format=%H", "--", path)
        if not _run_git(repo, "status", "--porcelain", "--", path) else None,
        "hash_algorithm": algorithm,
        "content_hash": ref[algorithm],
    }


def dataset_info(folder: Path, repo: Path, tags: dict) -> dict:
    """DVC 포인터와 실제 라벨, 공유 이미지의 원본을 구분해 추적한다."""
    folder = recorded_path(folder, repo).resolve()
    reference = _dvc_reference(folder, repo)
    images = folder / "images"
    if images.is_symlink() and images.resolve().parent != folder:
        reference["images"] = _dvc_reference(images.resolve().parent, repo)
    return {
        "name": tags["dataset"],
        "path": str(folder.relative_to(repo.resolve())) if folder.is_relative_to(repo.resolve()) else str(folder),
        "version": tags["dataset_hash"],
        "hash_source": dataset_hash_source(folder)[1],
        "split_hash": tags["split_hash"],
        "dvc": reference,
        "annotations": {
            p.stem: file_sha256(p) for p in sorted((folder / "annotations").glob("*.json"))
        },
    }


def dataset_display_name(folder: Path, repo: Path, metadata: dict) -> str:
    """가공본은 실제 폴더명을 사용한다. 과거 metadata.yaml은 수정하지 않는다."""
    real = recorded_path(folder, repo).resolve()
    if real.parent.name in ("raw", "full", "smoke") and real.parent.parent == (repo / "data/processed").resolve():
        return real.name
    return str(metadata.get("name") or folder.name)


def collect(dataset_dir: Path, repo_dir: Path) -> dict[str, str]:
    dataset_dir = recorded_path(dataset_dir, repo_dir)
    meta_path = dataset_dir / "metadata.yaml"
    metadata = {}
    if meta_path.is_file():
        metadata = read_yaml(meta_path) or {}

    dataset_name = dataset_display_name(dataset_dir, repo_dir, metadata)
    source = metadata.get("dataset_folder")
    if isinstance(source, list) and all(isinstance(folder, str) for folder in source):
        source = ",".join(source)
    splits_file = metadata.get("splits_file")
    split_hash = _split_hash(splits_file, repo_dir) if splits_file else None

    commit = _run_git(repo_dir, "rev-parse", "HEAD") or "unknown"
    branch = _run_git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD") or "unknown"
    status = _run_git(repo_dir, "status", "--porcelain")
    dirty = "unknown" if status is None else ("true" if status else "false")

    return {
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": dirty,
        "dataset": dataset_name,
        "dataset_source": source if isinstance(source, str) and source else "unknown",
        "dataset_hash": _dataset_hash(dataset_dir),
        "split_hash": split_hash[:12] if split_hash else "unknown",
    }
