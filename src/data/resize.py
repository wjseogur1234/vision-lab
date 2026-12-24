"""가공 데이터셋의 이미지를 줄여 새 데이터셋으로 저장한다.

원본 이미지는 읽기만 한다. 결과 이미지와 라벨은 새 폴더에 쓴다.
"""

import csv
import logging
import shutil
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from utils.file_io import read_json, read_yaml, sha256_file, write_csv

from .dataset_input import resolve_image_root
from .dataset_output import finalize_dataset, write_annotations

logger = logging.getLogger(__name__)


def target_size(width, height, max_side):
    scale = min(1.0, max_side / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def resize_image(task):
    source, dest, max_side, quality = task
    dest = Path(dest)
    with Image.open(source) as image:
        original = image.size
        size = target_size(*original, max_side)
        if dest.is_file():
            return str(dest), original, size
        # JPEG를 줄인 배율로 디코딩한다. 결과 크기보다 작아지지 않는다.
        image.draft("RGB", size)
        resized = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    resized.save(partial, "JPEG", quality=quality)
    partial.rename(dest)
    return str(dest), original, size


def scale_document(document, sizes):
    """sizes: file_name -> (원본 크기, 결과 크기)"""
    factors = {}
    images = []
    for image in document["images"]:
        (width, height), (new_width, new_height) = sizes[image["file_name"]]
        if (width, height) != (image["width"], image["height"]):
            raise ValueError(f"라벨과 이미지 크기가 다릅니다: {image['file_name']}")
        factors[image["id"]] = (new_width / width, new_height / height)
        images.append(image | {"width": new_width, "height": new_height})
    annotations = []
    for annotation in document["annotations"]:
        sx, sy = factors[annotation["image_id"]]
        x, y, w, h = annotation["bbox"]
        box = [round(x * sx, 2), round(y * sy, 2), round(w * sx, 2), round(h * sy, 2)]
        annotations.append(annotation | {"bbox": box, "area": round(box[2] * box[3], 2)})
    return dict(document, images=images, annotations=annotations)


def _resize_images(names, source_dir, destination, max_side, quality, workers):
    tasks = [
        (str(source_dir / name), str(destination / name), max_side, quality)
        for name in names
    ]
    sizes = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        results = pool.map(resize_image, tasks, chunksize=32)
        for name, (_, original, size) in tqdm(
            zip(names, results), total=len(names), desc="이미지 줄이기", unit="장",
        ):
            sizes[name] = (original, size)
    return sizes


def _write_resized_manifest(source, destination, sizes):
    with source.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    for row in rows:
        new_width, new_height = sizes[row["file_name"]][1]
        row["width"], row["height"] = new_width, new_height
        if "image_sha256" in row:
            row["image_sha256"] = sha256_file(destination.parent / "images" / row["file_name"])
    write_csv(destination, fields, rows)


def resize_dataset(source_dir, destination, max_side, quality, workers, overwrite=False,
                   command=""):
    source_dir, destination = Path(source_dir), Path(destination)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"이미 있습니다: {destination}")
    temporary = destination.with_name(destination.name + ".tmp")
    source = source_dir.resolve()
    for output in (destination, temporary):
        resolved = output.resolve()
        if resolved.is_relative_to(source) or source.is_relative_to(resolved):
            raise ValueError(f"원본과 출력 경로가 겹칩니다: {source_dir}, {output}")
    if max_side < 1:
        raise ValueError("max_side는 1 이상이어야 합니다.")
    metadata = read_yaml(source_dir / "metadata.yaml")
    documents = {
        path.name: read_json(path)
        for path in sorted((source_dir / "annotations").glob("*.json"))
    }
    names = sorted({image["file_name"] for doc in documents.values() for image in doc["images"]})
    if any(Path(n).is_absolute() or ".." in Path(n).parts for n in names):
        raise ValueError("잘못된 이미지 상대 경로입니다.")

    sizes = _resize_images(
        names, resolve_image_root(source_dir, metadata), temporary / "images", max_side, quality, workers
    )

    annotations_dir = temporary / "annotations"
    annotations_dir.mkdir(parents=True, exist_ok=True)
    for filename, document in documents.items():
        write_annotations(annotations_dir / filename, scale_document(document, sizes))

    _write_resized_manifest(source_dir / "manifest.csv", temporary / "manifest.csv", sizes)
    shutil.copyfile(source_dir / "issues.csv", temporary / "issues.csv")

    metadata = {
        **metadata,
        "name": destination.name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": command,
        "image_root": (destination / "images").as_posix(),
        "manifest_sha256": sha256_file(temporary / "manifest.csv"),
        "resized_from": {
            "name": source_dir.name,
            "created": metadata.get("created"),
            "command": metadata.get("command"),
            "max_side": max_side,
            "jpeg_quality": quality,
            "images": len(names),
        },
    }
    finalize_dataset(temporary, destination, metadata)
    logger.info("데이터셋 저장: %s (%d장)", destination, len(names))
    return metadata
