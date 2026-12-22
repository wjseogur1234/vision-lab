"""전처리 단계마다 산출물을 만든다. 분할 안은 검토 후 COCO 생성에 쓴다."""

import logging
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from data import build_coco, child_frames, raw_manifest, resize, split_locations
from utils.file_io import read_yaml

logger = logging.getLogger(__name__)


class InvalidPreparationOptions(ValueError):
    """원본 데이터를 처리하기 전에 확인할 수 있는 설정 오류."""


def build_raw_manifests(
    *,
    dataset: list[str | int],
    known_datasets: list[str],
    raw_dir: Path,
    output_dir: Path,
    fields: list[str],
    image_suffixes: list[str],
    time_of_day: dict[str, str],
) -> dict[str, Counter]:
    """요청한 순서대로 데이터셋마다 한 번씩 manifest를 만든다."""
    datasets = dict.fromkeys(str(name).zfill(3) for name in dataset)
    unknown = datasets.keys() - set(known_datasets)
    if unknown:
        raise InvalidPreparationOptions(f"알 수 없는 dataset: {sorted(unknown)}")

    counts = {}
    for code in datasets:
        destination = output_dir / code / "manifest.csv"
        try:
            root = raw_manifest.find_dataset_root(raw_dir, code)
            rows = raw_manifest.write_manifest(
                root, code, destination, fields, image_suffixes, time_of_day
            )
        except (OSError, ValueError, KeyError, ET.ParseError) as error:
            raise ValueError(f"{code}: {error}") from error
        counts[code] = rows
        summary = ", ".join(f"{status}={count}" for status, count in sorted(rows.items()))
        logger.info("%s: %s", destination, summary)
    return counts


def propose_splits(
    *,
    manifest: Path,
    output: Path,
    ratios: dict[str, float],
    seed: int,
    trials: int,
    min_locations: int,
    min_person_images: int,
    required_kinds: list[str],
    required_heights: list[str],
    child_zone: dict | None = None,
    reuse_locations: bool = False,
) -> dict:
    """분할 안을 저장한다. 기존 101 배정을 유지하면 110만 다시 나눈다."""
    if reuse_locations:
        plan = split_locations.reuse_location_plan(
            read_yaml(output), manifest, ratios, seed, child_zone
        )
        split_locations.write_split_plan(output, plan)
        return plan

    stats = split_locations.location_stats(manifest)
    logger.info("manifest: %s (장소 %d곳)", manifest, len(stats))
    plan = split_locations.location_plan(
        stats,
        manifest,
        ratios,
        seed,
        trials,
        min_locations,
        min_person_images,
        required_kinds,
        required_heights,
        child=child_zone,
    )
    split_locations.write_split_plan(output, plan)
    total = sum(item["person_images"] for item in stats.values())
    for split, group in plan["splits"].items():
        summary = split_locations.group_summary(stats, group)
        logger.info(
            "%s: 장소 %d, 이미지 %d, 보행자 이미지 %d (%.1f%%), 카메라 %s, 높이 %s",
            split,
            summary["locations"],
            summary["images"],
            summary["person_images"],
            summary["person_images"] / total * 100,
            summary["kinds"],
            summary["heights"],
        )
    logger.info("분할 안 저장: %s", output)
    return plan


def extract_child_frames(split_plan: Path, raw_dir: Path, output_dir: Path) -> tuple[Path, int]:
    """분할 안에 지정된 110 영상에서 프레임을 추출한다."""
    child = read_yaml(split_plan)["child_zone"]
    destination = output_dir / child["frames_folder"]
    count = child_frames.extract_frames(
        Path(child["source_manifest"]),
        raw_dir / child["dataset_folder"],
        destination,
        child["frames_per_video"],
    )
    return destination, count


def build_coco_dataset(
    *,
    name: str,
    split_plan: dict,
    manifest: Path,
    raw_dir: Path,
    dataset_folder: str,
    output_dir: Path,
    config_dir: Path,
    source_category: int,
    class_name: str,
    background_ratio: float,
    fraction: float,
    seed: int,
    manifest_fields: list[str],
    issue_fields: list[str],
    frames_root: Path | None = None,
    overwrite: bool = False,
    splits_file: str | None = None,
    command: str = "",
) -> dict:
    """검토한 분할 안으로 COCO 데이터셋과 학습 설정을 만든다."""
    if not 0 <= background_ratio < 1 or not 0 < fraction <= 1:
        raise InvalidPreparationOptions(
            "background_ratio는 [0, 1), fraction은 (0, 1] 범위여야 합니다."
        )
    if not overwrite:
        available = build_coco.free_name(name, output_dir, config_dir)
        if available != name:
            logger.warning("%s이 이미 있어 %s로 만듭니다.", name, available)
        name = available
    destination = output_dir / name

    split_names, split_of = build_coco.load_splits(split_plan)
    logger.info("분할 안: %s (분할 %s, 장소 %d곳)", splits_file, split_names, len(split_of))
    selected, issues, source_info = build_coco.prepare(
        split_plan,
        split_names,
        split_of,
        manifest,
        raw_dir,
        dataset_folder,
        source_category,
        background_ratio,
        fraction,
        seed,
        frames_root=frames_root or output_dir,
    )
    manifest_fields, issue_fields, image_sources, image_root = build_coco.dataset_layout(
        split_plan,
        source_info,
        raw_dir,
        frames_root or output_dir,
        destination,
        manifest_fields,
        issue_fields,
    )
    metadata = build_coco.write_dataset(
        destination,
        selected,
        issues,
        split_names,
        class_name,
        manifest_fields,
        issue_fields,
        provenance={
            "command": command,
            **source_info,
            "splits_file": splits_file,
            "image_root": image_root.as_posix(),
            "classes": {1: class_name},
            "background_ratio": background_ratio,
            "fraction": fraction,
            "seed": seed,
        },
        overwrite=overwrite,
        image_sources=image_sources,
    )
    build_coco.write_config(
        config_dir / f"{name}.yaml",
        destination,
        image_root,
        split_names,
        class_name,
    )
    return metadata


def resize_dataset(
    *,
    source: str,
    name: str,
    output_dir: Path,
    config_dir: Path,
    max_side: int,
    quality: int,
    workers: int,
    overwrite: bool = False,
    command: str = "",
) -> dict:
    """보행자 데이터셋을 축소하고 학습 설정을 함께 저장한다."""
    destination = output_dir / name
    config_path = config_dir / f"{name}.yaml"
    if config_path.exists() and not overwrite:
        raise FileExistsError(f"이미 있습니다: {config_path}")
    metadata = resize.resize_dataset(
        output_dir / source,
        destination,
        max_side,
        quality,
        workers,
        overwrite=overwrite,
        command=command,
    )
    build_coco.write_config(
        config_path,
        destination,
        destination / "images",
        [s for s in ("train", "val", "test")
         if (destination / "annotations" / f"{s}.json").is_file()],
        "person",
        generator="scripts/data/resize_dataset.py",
    )
    return metadata
