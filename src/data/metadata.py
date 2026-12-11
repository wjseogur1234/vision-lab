"""평가용 이미지·객체 메타데이터 구축 및 검증 모듈 (TASK-05, MD-1~MD-6).

스키마 기준: docs/wiki/phase_2/concepts/metadata-schema.md
"""

import csv
import hashlib
import json
import logging
import re
import shutil
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
SMALL_AREA_MAX = 32 * 32
MEDIUM_AREA_MAX = 96 * 96
BORDER_MARGIN_PX = 1.0
CAPTURE_GROUP_RE = re.compile(r"^(\d{4}_\d{2}_\d{2}_\d{2}_\d{2})_")

IMAGE_FIELDS = (
    "file_name",
    "split",
    "image_id",
    "source",
    "media_type",
    "location",
    "capture_group",
    "camera",
    "camera_kind",
    "video_id",
    "weather",
    "time_of_day",
    "width",
    "height",
    "person_count",
    "presence",
    "density",
    "crosswalk",
    "road_type",
    "light",
    "blocked",
    "resolution",
)

OBJECT_FIELDS = (
    "file_name",
    "split",
    "image_id",
    "ann_id",
    "x",
    "y",
    "w",
    "h",
    "area",
    "size_bucket",
    "touches_border",
    "source",
)

RAW_META_FIELDS = ("crosswalk", "road_type", "light", "blocked", "resolution")

ALLOWED_IMAGE_VALUES = {
    "split": {"train", "val", "test"},
    "source": {"101", "110", "unknown"},
    "media_type": {"image", "video_frame", "unknown"},
    "weather": {"sunny", "cloudy", "rainy", "snow", "foggy", "missing", "unknown"},
    "time_of_day": {"dawn", "morning", "day", "afternoon", "missing", "unknown"},
    "presence": {"positive", "negative"},
    "density": {"none", "single", "multiple", "crowd"},
}

ALLOWED_OBJECT_VALUES = {
    "split": {"train", "val", "test"},
    "size_bucket": {"small", "medium", "large"},
    "touches_border": {"true", "false"},
    "source": {"101", "110", "unknown"},
}


def sha256_prefix(path: Path, length: int = 12) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def density_bucket(count: int) -> str:
    if count <= 0:
        return "none"
    if count == 1:
        return "single"
    if count <= 9:
        return "multiple"
    return "crowd"


def size_bucket(area: float) -> str:
    if area < SMALL_AREA_MAX:
        return "small"
    if area < MEDIUM_AREA_MAX:
        return "medium"
    return "large"


def touches_border(bbox: Sequence[float], width: float, height: float) -> bool:
    x, y, w, h = (float(v) for v in bbox)
    return (
        x <= BORDER_MARGIN_PX
        or y <= BORDER_MARGIN_PX
        or (x + w) >= (width - BORDER_MARGIN_PX)
        or (y + h) >= (height - BORDER_MARGIN_PX)
    )


def extract_capture_group(video_id: str) -> str:
    match = CAPTURE_GROUP_RE.match(video_id)
    return match.group(1) if match else video_id


def _camera_kind(camera: str) -> str:
    cleaned = camera.strip()
    if len(cleaned) >= 2 and cleaned[:2].isalpha():
        return cleaned[:2].upper()
    return "unknown"


def _normalize_meta_value(value: object) -> str:
    if value is None:
        return "unknown"
    text = str(value).strip()
    return text if text else "unknown"


def _load_101_raw_meta_for_file(
    json_path: Path,
    cache: dict[Path, dict[int, dict[str, str]]],
) -> dict[int, dict[str, str]] | None:
    if json_path in cache:
        return cache[json_path]
    if not json_path.is_file():
        return None
    try:
        data = json.loads(json_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    meta_by_id = {m.get("id"): m for m in data.get("meta", []) if isinstance(m, dict)}
    by_image_id: dict[int, dict[str, str]] = {}
    for img in data.get("images", []):
        img_id = img.get("id")
        meta = meta_by_id.get(img.get("meta_id"), {})
        if img_id is not None:
            by_image_id[int(img_id)] = {
                field: _normalize_meta_value(meta.get(field)) for field in RAW_META_FIELDS
            }
    cache[json_path] = by_image_id
    return by_image_id


def _find_101_folder(metadata: dict, raw_dir: Path) -> Path | None:
    folders = metadata.get("dataset_folder")
    if isinstance(folders, str):
        folders = [folders]
    if isinstance(folders, list):
        for folder in folders:
            if isinstance(folder, str) and folder.startswith("101."):
                candidate = raw_dir / folder
                if candidate.is_dir():
                    return candidate
    if raw_dir.is_dir():
        for entry in sorted(raw_dir.iterdir()):
            if entry.name.startswith("101.") and entry.is_dir():
                return entry
    return None


def validate_metadata_tables(
    image_rows: Sequence[dict],
    object_rows: Sequence[dict],
    expected_images: set[tuple[str, str]],
    expected_objects: set[tuple[str, int]],
) -> None:
    """저장 전 검사 5가지를 수행한다(metadata-schema 6절)."""
    seen_images: set[tuple[str, str]] = set()
    person_count_sum = 0
    for row in image_rows:
        for col in IMAGE_FIELDS:
            val = row.get(col)
            if val is None or str(val) == "":
                raise ValueError(f"images.csv에 빈 값이 있습니다: col={col}, row={row}")
        key = (row["split"], row["file_name"])
        if key in seen_images:
            raise ValueError(f"images.csv에 중복 이미지가 있습니다: {key}")
        seen_images.add(key)
        person_count_sum += int(row["person_count"])
        for col, allowed in ALLOWED_IMAGE_VALUES.items():
            if row[col] not in allowed:
                raise ValueError(f"images.csv 허용 밖 값: {col}={row[col]!r}")

    if seen_images != expected_images:
        missing_n = len(expected_images - seen_images)
        extra_n = len(seen_images - expected_images)
        raise ValueError(
            f"COCO 이미지와 images.csv가 일치하지 않습니다: missing={missing_n}, extra={extra_n}"
        )

    seen_objects: set[tuple[str, int]] = set()
    for row in object_rows:
        for col in OBJECT_FIELDS:
            val = row.get(col)
            if val is None or str(val) == "":
                raise ValueError(f"objects.csv에 빈 값이 있습니다: col={col}, row={row}")
        key = (row["split"], int(row["ann_id"]))
        if key in seen_objects:
            raise ValueError(f"objects.csv에 중복 상자가 있습니다: {key}")
        seen_objects.add(key)
        for col, allowed in ALLOWED_OBJECT_VALUES.items():
            if row[col] not in allowed:
                raise ValueError(f"objects.csv 허용 밖 값: {col}={row[col]!r}")

    if seen_objects != expected_objects:
        missing_n = len(expected_objects - seen_objects)
        extra_n = len(seen_objects - expected_objects)
        raise ValueError(
            f"COCO 상자와 objects.csv가 일치하지 않습니다: missing={missing_n}, extra={extra_n}"
        )

    if person_count_sum != len(object_rows):
        raise ValueError(
            f"person_count 합계({person_count_sum})와 objects.csv 행 수({len(object_rows)})가 다릅니다."
        )


def verify_metadata_inputs(metadata_dir: Path, dataset_dir: Path) -> dict:
    """평가 시 build.json의 입력 파일 해시가 현재 데이터셋과 일치하는지 검증한다."""
    build_path = Path(metadata_dir) / "build.json"
    if not build_path.is_file():
        raise FileNotFoundError(f"메타데이터 build.json이 없습니다: {build_path}")
    build = json.loads(build_path.read_text(encoding="utf-8"))
    for rel_path, expected_hash in build.get("inputs", {}).items():
        actual_path = Path(dataset_dir) / rel_path
        if not actual_path.is_file():
            raise FileNotFoundError(f"메타데이터 입력 파일이 없습니다: {actual_path}")
        actual_hash = sha256_prefix(actual_path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"메타데이터 입력 해시 불일치({rel_path}): "
                f"build={expected_hash}, current={actual_hash}. build_metadata.py를 다시 실행하세요."
            )
    return build


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_metadata(
    dataset_dir: Path,
    output_dir: Path,
    *,
    raw_dir: Path = Path("data/raw"),
    splits: Sequence[str] = ("train", "val", "test"),
    enrich_raw_meta: bool = True,
    overwrite: bool = False,
    command: str = "",
) -> dict:
    """데이터셋의 images.csv, objects.csv, build.json을 생성하고 검증한다."""
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"데이터셋 폴더가 없습니다: {dataset_dir}")
    if output_dir.exists() and not overwrite:
        raise FileExistsError(
            f"메타데이터 폴더가 이미 있습니다: {output_dir}. overwrite=true로 덮어쓰세요."
        )

    metadata_path = dataset_dir / "metadata.yaml"
    ds_meta = (
        yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.is_file()
        else {}
    )
    dataset_name = ds_meta.get("name") or dataset_dir.name

    inputs_hash: dict[str, str] = {}
    manifest_path = dataset_dir / "manifest.csv"
    manifest_by_key: dict[tuple[str, str], dict] = {}
    if manifest_path.is_file():
        inputs_hash["manifest.csv"] = sha256_prefix(manifest_path)
        with manifest_path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                manifest_by_key[(row.get("split", ""), row.get("file_name", ""))] = row

    documents: dict[str, dict] = {}
    for split in splits:
        ann_path = dataset_dir / "annotations" / f"{split}.json"
        if not ann_path.is_file():
            raise FileNotFoundError(f"{split} COCO JSON이 없습니다: {ann_path}")
        inputs_hash[f"annotations/{split}.json"] = sha256_prefix(ann_path)
        documents[split] = json.loads(ann_path.read_text(encoding="utf-8"))

    raw_101_root = _find_101_folder(ds_meta, Path(raw_dir)) if enrich_raw_meta else None
    raw_meta_cache: dict[Path, dict[int, dict[str, str]]] = {}
    raw_meta_hits = 0

    image_rows: list[dict] = []
    object_rows: list[dict] = []
    expected_images: set[tuple[str, str]] = set()
    expected_objects: set[tuple[str, int]] = set()

    for split, doc in documents.items():
        anns_by_img: dict[int, list[dict]] = {}
        for ann in doc.get("annotations", []):
            anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)
            expected_objects.add((split, int(ann["id"])))

        for img in doc.get("images", []):
            img_id = int(img["id"])
            fname = img["file_name"]
            width = int(img["width"])
            height = int(img["height"])
            expected_images.add((split, fname))

            mrow = manifest_by_key.get((split, fname), {})
            source = (mrow.get("source") or "").strip()
            if not source:
                if fname.startswith("101."):
                    source = "101"
                elif fname.startswith("110."):
                    source = "110"
                else:
                    source = "unknown"

            media_type = (mrow.get("media_type") or "").strip() or (
                "image" if source == "101" else "unknown"
            )

            anns = anns_by_img.get(img_id, [])
            person_count = len(anns)
            presence = "positive" if person_count > 0 else "negative"
            density = density_bucket(person_count)

            if source == "101":
                location = (mrow.get("location") or "").strip() or "unknown"
                camera = (mrow.get("camera") or "").strip() or "unknown"
                camera_kind = _camera_kind(camera) if camera != "unknown" else "unknown"
                weather = (mrow.get("weather") or "").strip().lower() or "unknown"
                time_of_day = (mrow.get("time_of_day") or "").strip().lower() or "unknown"
                capture_group = "missing"
                video_id = "missing"

                raw_vals = {field: "unknown" for field in RAW_META_FIELDS}
                label_file = (mrow.get("label_file") or "").strip()
                label_img_id = (mrow.get("label_image_id") or "").strip()
                if raw_101_root is not None and label_file and label_img_id:
                    meta_map = _load_101_raw_meta_for_file(
                        raw_101_root / label_file, raw_meta_cache
                    )
                    if meta_map is not None and int(label_img_id) in meta_map:
                        raw_vals = meta_map[int(label_img_id)]
                        raw_meta_hits += 1
            elif source == "110":
                location = "missing"
                camera = "missing"
                camera_kind = "missing"
                weather = "missing"
                time_of_day = "missing"
                video_id = (mrow.get("video_id") or "").strip() or "unknown"
                capture_group = (
                    extract_capture_group(video_id) if video_id != "unknown" else "unknown"
                )
                raw_vals = {field: "missing" for field in RAW_META_FIELDS}
            else:
                location = "unknown"
                camera = "unknown"
                camera_kind = "unknown"
                weather = "unknown"
                time_of_day = "unknown"
                video_id = "unknown"
                capture_group = "unknown"
                raw_vals = {field: "unknown" for field in RAW_META_FIELDS}

            image_rows.append(
                {
                    "file_name": fname,
                    "split": split,
                    "image_id": img_id,
                    "source": source,
                    "media_type": media_type,
                    "location": location,
                    "capture_group": capture_group,
                    "camera": camera,
                    "camera_kind": camera_kind,
                    "video_id": video_id,
                    "weather": weather,
                    "time_of_day": time_of_day,
                    "width": width,
                    "height": height,
                    "person_count": person_count,
                    "presence": presence,
                    "density": density,
                    **raw_vals,
                }
            )

            for ann in anns:
                x, y, w, h = (float(v) for v in ann["bbox"])
                area = float(ann.get("area", w * h))
                object_rows.append(
                    {
                        "file_name": fname,
                        "split": split,
                        "image_id": img_id,
                        "ann_id": int(ann["id"]),
                        "x": round(x, 2),
                        "y": round(y, 2),
                        "w": round(w, 2),
                        "h": round(h, 2),
                        "area": round(area, 2),
                        "size_bucket": size_bucket(area),
                        "touches_border": "true"
                        if touches_border((x, y, w, h), width, height)
                        else "false",
                        "source": source,
                    }
                )

    validate_metadata_tables(image_rows, object_rows, expected_images, expected_objects)

    raw_meta_status = "used" if raw_meta_hits > 0 else "not_accessible"
    counts: dict[str, object] = {
        "total_images": len(image_rows),
        "total_objects": len(object_rows),
        "raw_meta_enriched_images": raw_meta_hits,
        "by_split": {},
    }
    for split in splits:
        sp_imgs = [r for r in image_rows if r["split"] == split]
        sp_objs = [r for r in object_rows if r["split"] == split]
        counts["by_split"][split] = {
            "images": len(sp_imgs),
            "objects": len(sp_objs),
            "source": dict(sorted(Counter(r["source"] for r in sp_imgs).items())),
            "presence": dict(sorted(Counter(r["presence"] for r in sp_imgs).items())),
            "density": dict(sorted(Counter(r["density"] for r in sp_imgs).items())),
            "weather": dict(sorted(Counter(r["weather"] for r in sp_imgs).items())),
            "time_of_day": dict(sorted(Counter(r["time_of_day"] for r in sp_imgs).items())),
            "crosswalk": dict(sorted(Counter(r["crosswalk"] for r in sp_imgs).items())),
            "road_type": dict(sorted(Counter(r["road_type"] for r in sp_imgs).items())),
            "light": dict(sorted(Counter(r["light"] for r in sp_imgs).items())),
            "blocked": dict(sorted(Counter(r["blocked"] for r in sp_imgs).items())),
            "resolution": dict(sorted(Counter(r["resolution"] for r in sp_imgs).items())),
            "size_bucket": dict(sorted(Counter(r["size_bucket"] for r in sp_objs).items())),
            "touches_border": dict(sorted(Counter(r["touches_border"] for r in sp_objs).items())),
        }

    build_info = {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset_name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": command,
        "inputs": inputs_hash,
        "raw_meta": raw_meta_status,
        "rules": {
            "density": {"none": "0", "single": "1", "multiple": "2-9", "crowd": ">=10"},
            "size_bucket": {
                "small": f"<{SMALL_AREA_MAX}",
                "medium": f"{SMALL_AREA_MAX}..<{MEDIUM_AREA_MAX}",
                "large": f">={MEDIUM_AREA_MAX}",
            },
            "touches_border_px": BORDER_MARGIN_PX,
        },
        "counts": counts,
    }

    temporary = output_dir.with_name(output_dir.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True, exist_ok=True)
    _write_csv(temporary / "images.csv", IMAGE_FIELDS, image_rows)
    _write_csv(temporary / "objects.csv", OBJECT_FIELDS, object_rows)
    (temporary / "build.json").write_text(
        json.dumps(build_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary.rename(output_dir)
    logger.info(
        "메타데이터 저장 완료: %s (images=%d, objects=%d, raw_meta=%s)",
        output_dir,
        len(image_rows),
        len(object_rows),
        raw_meta_status,
    )
    return build_info
