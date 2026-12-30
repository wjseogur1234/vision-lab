"""가공 데이터셋의 어노테이션과 메타데이터를 저장한다."""

import json
import os
import shutil
from pathlib import Path

from data.catalog import refresh_for
from utils.file_io import write_yaml


def link_images(root, source):
    """파생본과 같은 깊이의 임시 폴더에서 실제 이미지 폴더를 직접 연결한다."""
    target = (source / "images").resolve(strict=True)
    (root / "images").symlink_to(os.path.relpath(target, root.resolve()), target_is_directory=True)


def prepare_output_directory(destination: Path) -> Path:
    """이전 작업에서 남은 임시 폴더를 비우고 새로 만든다."""
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True, exist_ok=True)
    return temporary


def publish_directory(temporary: Path, destination: Path) -> None:
    """모든 파일을 쓴 뒤 임시 폴더를 결과 폴더로 옮긴다."""
    if destination.exists():
        shutil.rmtree(destination)
    temporary.rename(destination)


def write_annotations(path, document):
    # 큰 COCO JSON이라 들여쓰지 않는다. 바이트가 바뀌면 DVC 해시도 바뀌므로 write_json을 쓰지 않는다.
    with path.open("w", encoding="utf-8") as stream:
        json.dump(document, stream, ensure_ascii=False)


def finalize_dataset(temporary, destination, metadata):
    write_yaml(temporary / "metadata.yaml", metadata)
    publish_directory(temporary, destination)
    refresh_for(destination)
