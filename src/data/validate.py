"""가공 데이터셋 품질 검증 모듈 (TASK-01, DV-1~DV-9).

데이터셋 폴더는 읽기만 한다. 결과는 outputs/validation/<데이터셋>/에 저장한다.
"""

import csv
import hashlib
import json
import logging
import math
import random
import re
import shutil
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import yaml
from PIL import Image, UnidentifiedImageError

from inference.visualize import GT_COLOR, draw_boxes, save_image

logger = logging.getLogger(__name__)

SMALL_AREA_MAX = 32 * 32
MEDIUM_AREA_MAX = 96 * 96
CAPTURE_GROUP_RE = re.compile(r"^(\d{4}_\d{2}_\d{2}_\d{2}_\d{2})_")
ISSUE_FIELDS = ("check", "split", "file_name", "ann_id", "detail")


def file_sha256_prefix(path: Path, length: int = 12) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def size_bucket(area: float) -> str:
    if area < SMALL_AREA_MAX:
        return "small"
    if area < MEDIUM_AREA_MAX:
        return "medium"
    return "large"


def count_bucket(count: int) -> str:
    if count == 0:
        return "0"
    if count == 1:
        return "1"
    if count <= 5:
        return "2-5"
    if count <= 9:
        return "6-9"
    return "10+"


def extract_capture_group(video_id: str) -> str | None:
    if not video_id:
        return None
    match = CAPTURE_GROUP_RE.match(video_id)
    return match.group(1) if match else video_id


def _quantile(sorted_values: list[float], q: float) -> float | None:
    if not sorted_values:
        return None
    idx = (len(sorted_values) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(sorted_values[lo], 2)
    frac = idx - lo
    return round(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac, 2)


def resolve_image_root(dataset_dir: Path, metadata: dict | None = None) -> Path:
    """데이터셋의 실제 이미지 루트 폴더를 찾는다."""
    dataset_dir = Path(dataset_dir)
    if metadata is None:
        meta_path = dataset_dir / "metadata.yaml"
        metadata = (
            yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
            if meta_path.is_file()
            else {}
        )
    configured = metadata.get("image_root")
    if configured:
        candidate = Path(configured)
        if candidate.is_dir():
            return candidate
    images_dir = dataset_dir / "images"
    if images_dir.is_dir():
        return images_dir
    return Path("data/raw")


def _inspect_image_file(
    task: tuple[Path, str, int, int, bool, bool],
) -> tuple[str, str | None, str | None, tuple[int, int] | None]:
    """이미지 1장을 검사한다. 반환: (file_name, error_code, sha256_hex, actual_size)."""
    image_root, file_name, expected_w, expected_h, check_decode, compute_hash = task
    path = image_root / file_name
    if not path.is_file():
        return file_name, "missing_image", None, None

    digest_hex = None
    if compute_hash:
        digest = hashlib.sha256()
        try:
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            digest_hex = digest.hexdigest()
        except OSError:
            return file_name, "corrupt_image", None, None

    actual_size = None
    if check_decode:
        try:
            with Image.open(path) as img:
                img.load()
                actual_size = img.size
        except (OSError, UnidentifiedImageError, ValueError):
            return file_name, "corrupt_image", digest_hex, None
        if actual_size != (expected_w, expected_h):
            return file_name, "size_mismatch", digest_hex, actual_size

    return file_name, None, digest_hex, actual_size


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _save_gt_samples(
    documents: dict[str, dict],
    anns_by_split_image: dict[str, dict[int, list[dict]]],
    image_root: Path,
    samples_dir: Path,
    sample_count: int,
    seed: int,
) -> list[str]:
    samples_dir.mkdir(parents=True, exist_ok=True)
    if sample_count <= 0:
        return []
    rng = random.Random(seed)
    splits = [split for split in documents if documents[split].get("images")]
    if not splits:
        return []
    per_split = max(1, math.ceil(sample_count / len(splits)))
    saved: list[str] = []

    for split in splits:
        images = sorted(documents[split]["images"], key=lambda item: item["file_name"])
        anns_map = anns_by_split_image[split]
        positives = [img for img in images if anns_map.get(img["id"])]
        negatives = [img for img in images if not anns_map.get(img["id"])]
        chosen: list[dict] = []
        pos_quota = max(1, per_split - (1 if negatives and per_split >= 3 else 0))
        if positives:
            chosen.extend(rng.sample(positives, min(pos_quota, len(positives))))
        rem = per_split - len(chosen)
        if rem > 0 and negatives:
            chosen.extend(rng.sample(negatives, min(rem, len(negatives))))

        for idx, img in enumerate(chosen):
            if len(saved) >= sample_count:
                break
            path = image_root / img["file_name"]
            if not path.is_file():
                continue
            try:
                with Image.open(path) as raw:
                    gt_boxes = [
                        {"bbox": ann["bbox"], "label": "person"}
                        for ann in anns_map.get(img["id"], [])
                    ]
                    rendered = draw_boxes(
                        raw, gt_boxes, color=GT_COLOR, width=2, label_key=None, score_key=None
                    )
            except (OSError, UnidentifiedImageError):
                continue
            out_name = f"{split}_{idx:02d}_id{img['id']}.jpg"
            save_image(rendered, samples_dir / out_name)
            saved.append(out_name)
    return saved


def validate_dataset(
    dataset_dir: Path,
    output_dir: Path,
    *,
    splits: Sequence[str] = ("train", "val", "test"),
    sample_count: int = 12,
    seed: int = 0,
    overwrite: bool = False,
    check_image_decode: bool = True,
    check_content_duplicates: bool = True,
    workers: int = 8,
    image_root_override: Path | None = None,
) -> dict:
    """데이터셋 정합성·분포·누출·중복을 검증하고 결과를 저장한다."""
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"데이터셋 폴더가 없습니다: {dataset_dir}")
    if output_dir.exists() and not overwrite:
        raise FileExistsError(
            f"검증 출력 폴더가 이미 있습니다: {output_dir}. overwrite=true로 덮어쓰세요."
        )

    metadata_path = dataset_dir / "metadata.yaml"
    metadata = (
        yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
        if metadata_path.is_file()
        else {}
    )
    image_root = (
        Path(image_root_override)
        if image_root_override is not None
        else resolve_image_root(dataset_dir, metadata)
    )

    inputs_hash: dict[str, str] = {}
    documents: dict[str, dict] = {}
    for split in splits:
        ann_path = dataset_dir / "annotations" / f"{split}.json"
        if not ann_path.is_file():
            raise FileNotFoundError(f"{split} COCO JSON이 없습니다: {ann_path}")
        inputs_hash[f"annotations/{split}.json"] = file_sha256_prefix(ann_path)
        documents[split] = json.loads(ann_path.read_text(encoding="utf-8"))

    manifest_path = dataset_dir / "manifest.csv"
    manifest_rows: list[dict] = []
    if manifest_path.is_file():
        inputs_hash["manifest.csv"] = file_sha256_prefix(manifest_path)
        with manifest_path.open(encoding="utf-8", newline="") as stream:
            manifest_rows = list(csv.DictReader(stream))

    issues: list[dict] = []

    def add_issue(check: str, split: str, file_name: str, ann_id: int | str, detail: str) -> None:
        issues.append(
            {
                "check": check,
                "split": split,
                "file_name": file_name,
                "ann_id": str(ann_id) if ann_id != "" else "",
                "detail": detail,
            }
        )

    # 1) COCO 구조, bbox 범위, category_id 검증 (DV-2, DV-3)
    anns_by_split_image: dict[str, dict[int, list[dict]]] = {}
    images_by_split_name: dict[str, dict[str, dict]] = {}
    file_to_splits: dict[str, set[str]] = defaultdict(set)
    unique_image_tasks: dict[str, tuple[Path, str, int, int, bool, bool]] = {}

    presence_rows: list[dict] = []
    count_rows: list[dict] = []
    size_rows: list[dict] = []
    split_summary: dict[str, dict] = {}

    for split, doc in documents.items():
        valid_cat_ids = {cat["id"] for cat in doc.get("categories", [])}
        id_to_image: dict[int, dict] = {}
        name_to_image: dict[str, dict] = {}
        for img in doc.get("images", []):
            img_id = img["id"]
            fname = img["file_name"]
            if img_id in id_to_image:
                add_issue("duplicate_image_id", split, fname, "", f"image_id={img_id}")
            id_to_image[img_id] = img
            if fname in name_to_image:
                add_issue("duplicate_file_name", split, fname, "", "same split duplicate")
            name_to_image[fname] = img
            file_to_splits[fname].add(split)
            if fname not in unique_image_tasks:
                unique_image_tasks[fname] = (
                    image_root,
                    fname,
                    int(img["width"]),
                    int(img["height"]),
                    check_image_decode,
                    check_content_duplicates,
                )

        anns_map: dict[int, list[dict]] = defaultdict(list)
        areas_by_bucket: dict[str, list[float]] = defaultdict(list)
        all_areas: list[float] = []

        for ann in doc.get("annotations", []):
            ann_id = ann.get("id", "")
            img_id = ann.get("image_id")
            cat_id = ann.get("category_id")
            img = id_to_image.get(img_id)
            fname = img["file_name"] if img else ""

            if img is None:
                add_issue("unknown_image_id", split, "", ann_id, f"image_id={img_id}")
                continue
            if cat_id not in valid_cat_ids:
                add_issue("invalid_category_id", split, fname, ann_id, f"category_id={cat_id}")

            bbox = ann.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                add_issue("invalid_bbox", split, fname, ann_id, f"bbox={bbox!r}")
                continue
            x, y, w, h = (float(v) for v in bbox)
            if not all(math.isfinite(v) for v in (x, y, w, h)):
                add_issue("invalid_bbox", split, fname, ann_id, f"non-finite bbox={bbox!r}")
                continue
            if w <= 0.0 or h <= 0.0:
                add_issue("non_positive_bbox", split, fname, ann_id, f"w={w}, h={h}")
            img_w, img_h = float(img["width"]), float(img["height"])
            eps = 1e-2
            if x < -eps or y < -eps or x + w > img_w + eps or y + h > img_h + eps:
                add_issue(
                    "out_of_bounds_bbox",
                    split,
                    fname,
                    ann_id,
                    f"bbox={[x, y, w, h]} outside {int(img_w)}x{int(img_h)}",
                )

            anns_map[img_id].append(ann)
            area = float(ann.get("area", w * h))
            areas_by_bucket[size_bucket(area)].append(area)
            all_areas.append(area)

        anns_by_split_image[split] = anns_map
        images_by_split_name[split] = name_to_image

        # DV-5 분포 집계
        total_images = len(doc.get("images", []))
        counts = [len(anns_map.get(img["id"], [])) for img in doc.get("images", [])]
        negatives = sum(c == 0 for c in counts)
        positives = total_images - negatives
        total_boxes = sum(counts)

        presence_rows.append(
            {
                "split": split,
                "images": total_images,
                "positive": positives,
                "negative": negatives,
                "negative_ratio": round(negatives / total_images, 4) if total_images else 0.0,
                "boxes": total_boxes,
            }
        )

        bucket_counter = Counter(count_bucket(c) for c in counts)
        for bucket in ("0", "1", "2-5", "6-9", "10+"):
            n = bucket_counter[bucket]
            count_rows.append(
                {
                    "split": split,
                    "count_bucket": bucket,
                    "images": n,
                    "ratio": round(n / total_images, 4) if total_images else 0.0,
                }
            )

        for bucket in ("small", "medium", "large"):
            vals = sorted(areas_by_bucket[bucket])
            size_rows.append(
                {
                    "split": split,
                    "size_bucket": bucket,
                    "boxes": len(vals),
                    "ratio": round(len(vals) / total_boxes, 4) if total_boxes else 0.0,
                    "area_p10": _quantile(vals, 0.10) if vals else "",
                    "area_p50": _quantile(vals, 0.50) if vals else "",
                    "area_p90": _quantile(vals, 0.90) if vals else "",
                }
            )

        sorted_counts = sorted(counts)
        split_summary[split] = {
            "images": total_images,
            "positive": positives,
            "negative": negatives,
            "negative_ratio": round(negatives / total_images, 4) if total_images else 0.0,
            "boxes": total_boxes,
            "max_boxes_per_image": max(counts, default=0),
            "median_boxes_per_image": _quantile([float(c) for c in sorted_counts], 0.50),
            "size_buckets": {
                bucket: len(areas_by_bucket[bucket]) for bucket in ("small", "medium", "large")
            },
        }

    # 2) manifest.csv 1:1 매핑 검사 (DV-4) 및 분할 간 누출 검사 (DV-6)
    manifest_keys: set[tuple[str, str]] = set()
    locations_by_val: dict[str, set[str]] = defaultdict(set)
    cameras_by_val: dict[str, set[str]] = defaultdict(set)
    capture_groups_by_val: dict[str, set[str]] = defaultdict(set)

    if manifest_rows:
        for row in manifest_rows:
            split = row.get("split", "")
            fname = row.get("file_name", "")
            if split not in documents:
                continue
            key = (split, fname)
            if key in manifest_keys:
                add_issue("manifest_duplicate", split, fname, "", "duplicate row in manifest.csv")
            manifest_keys.add(key)

            img = images_by_split_name[split].get(fname)
            if img is None:
                add_issue("manifest_only", split, fname, "", "not in COCO annotations")
            else:
                expected_persons = row.get("num_persons")
                actual_persons = len(anns_by_split_image[split].get(img["id"], []))
                if expected_persons not in (None, "") and int(expected_persons) != actual_persons:
                    add_issue(
                        "manifest_person_count_mismatch",
                        split,
                        fname,
                        "",
                        f"manifest={expected_persons}, coco={actual_persons}",
                    )

            loc = (row.get("location") or "").strip()
            if loc:
                locations_by_val[loc].add(split)
            cam = (row.get("camera") or "").strip()
            if cam:
                cameras_by_val[cam].add(split)
            vid = (row.get("video_id") or "").strip()
            if vid:
                cg = extract_capture_group(vid)
                if cg:
                    capture_groups_by_val[cg].add(split)

        for split, name_map in images_by_split_name.items():
            for fname in name_map:
                if (split, fname) not in manifest_keys:
                    add_issue("coco_only", split, fname, "", "missing from manifest.csv")

    # 분할 간 누출 기록 (DV-6)
    for fname, split_set in sorted(file_to_splits.items()):
        if len(split_set) > 1:
            add_issue("leakage_file_name", ",".join(sorted(split_set)), fname, "", "cross-split")
    for loc, split_set in sorted(locations_by_val.items()):
        if len(split_set) > 1:
            add_issue("leakage_location", ",".join(sorted(split_set)), "", "", f"location={loc}")
    for cam, split_set in sorted(cameras_by_val.items()):
        if len(split_set) > 1:
            add_issue("leakage_camera", ",".join(sorted(split_set)), "", "", f"camera={cam}")
    for cg, split_set in sorted(capture_groups_by_val.items()):
        if len(split_set) > 1:
            add_issue(
                "leakage_capture_group",
                ",".join(sorted(split_set)),
                "",
                "",
                f"capture_group={cg}",
            )

    # 3) 이미지 파일 존재·디코딩·크기·내용 중복 검사 (DV-1, DV-7)
    logger.info("이미지 파일 검사 시작: %d장 (workers=%d)", len(unique_image_tasks), workers)
    content_hashes: dict[str, list[str]] = defaultdict(list)
    image_checked = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for fname, err, digest_hex, actual_size in pool.map(
            _inspect_image_file, unique_image_tasks.values()
        ):
            image_checked += 1
            split_label = ",".join(sorted(file_to_splits[fname]))
            if err == "missing_image":
                add_issue("missing_image", split_label, fname, "", "file does not exist")
            elif err == "corrupt_image":
                add_issue("corrupt_image", split_label, fname, "", "cannot open or decode")
            elif err == "size_mismatch":
                exp = unique_image_tasks[fname]
                add_issue(
                    "size_mismatch",
                    split_label,
                    fname,
                    "",
                    f"expected={exp[2]}x{exp[3]}, actual={actual_size[0]}x{actual_size[1]}",
                )
            if digest_hex is not None:
                content_hashes[digest_hex].append(fname)

    dup_groups_within = 0
    dup_groups_cross = 0
    for digest_hex, fnames in sorted(content_hashes.items()):
        if len(fnames) <= 1:
            continue
        sorted_names = sorted(fnames)
        sp_set = {sp for fn in sorted_names for sp in file_to_splits[fn]}
        if len(sp_set) > 1:
            dup_groups_cross += 1
            check_name = "cross_split_duplicate_content"
        else:
            dup_groups_within += 1
            check_name = "duplicate_content"
        add_issue(
            check_name,
            ",".join(sorted(sp_set)),
            sorted_names[0],
            "",
            f"sha256={digest_hex[:12]} count={len(sorted_names)} others={sorted_names[1:4]}",
        )

    # 4) 결과 저장 (DV-8)
    temporary = output_dir.with_name(output_dir.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True, exist_ok=True)

    _write_csv(temporary / "issues.csv", ISSUE_FIELDS, issues)
    _write_csv(
        temporary / "stats" / "presence.csv",
        ("split", "images", "positive", "negative", "negative_ratio", "boxes"),
        presence_rows,
    )
    _write_csv(
        temporary / "stats" / "objects_per_image.csv",
        ("split", "count_bucket", "images", "ratio"),
        count_rows,
    )
    _write_csv(
        temporary / "stats" / "size_distribution.csv",
        ("split", "size_bucket", "boxes", "ratio", "area_p10", "area_p50", "area_p90"),
        size_rows,
    )
    saved_samples = _save_gt_samples(
        documents, anns_by_split_image, image_root, temporary / "samples", sample_count, seed
    )

    issue_counts = dict(sorted(Counter(row["check"] for row in issues).items()))
    critical_checks = {
        "missing_image",
        "corrupt_image",
        "size_mismatch",
        "unknown_image_id",
        "invalid_category_id",
        "invalid_bbox",
        "non_positive_bbox",
        "out_of_bounds_bbox",
        "manifest_only",
        "coco_only",
        "manifest_person_count_mismatch",
        "leakage_file_name",
        "leakage_location",
        "leakage_camera",
        "leakage_capture_group",
        "cross_split_duplicate_content",
    }
    report = {
        "schema_version": 1,
        "dataset": metadata.get("name") or dataset_dir.name,
        "dataset_dir": str(dataset_dir),
        "image_root": str(image_root),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": inputs_hash,
        "checks": {
            "images_checked": image_checked,
            "check_image_decode": check_image_decode,
            "check_content_duplicates": check_content_duplicates,
            "duplicate_content_groups_within_split": dup_groups_within,
            "duplicate_content_groups_cross_split": dup_groups_cross,
            "total_issues": len(issues),
            "issue_counts": issue_counts,
            "passed_critical": not any(k in critical_checks for k in issue_counts),
        },
        "splits": split_summary,
        "samples": saved_samples,
    }
    (temporary / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary.rename(output_dir)
    logger.info(
        "데이터 검증 완료: %s (issues=%d, passed_critical=%s)",
        output_dir,
        len(issues),
        report["checks"]["passed_critical"],
    )
    return report
