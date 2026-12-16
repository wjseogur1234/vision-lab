"""가공 데이터셋 품질 검증 모듈 (TASK-01, DV-1~DV-9).

데이터셋 폴더는 읽기만 한다. 결과는 outputs/runs/detect/eval/data/<데이터셋>/에 저장한다.
"""

import logging
import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, UnidentifiedImageError

from utils.file_io import sha256_file, write_csv, write_json
from utils.visualizer import GT_COLOR, draw_boxes, save_image

from .child_zone import capture_group
from .dataset_input import read_dataset_inputs, read_dataset_metadata, resolve_image_root
from .metadata import size_bucket

logger = logging.getLogger(__name__)

ISSUE_FIELDS = ("check", "split", "file_name", "ann_id", "detail")
CRITICAL_CHECKS = frozenset(
    {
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
)

ImageTask = tuple[Path, str, int, int, bool, bool]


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


def _inspect_image_file(
    task: ImageTask,
) -> tuple[str, str | None, str | None, tuple[int, int] | None]:
    """이미지 1장을 검사한다. 반환: (file_name, error_code, sha256_hex, actual_size)."""
    image_root, file_name, expected_w, expected_h, check_decode, compute_hash = task
    path = image_root / file_name
    if not path.is_file():
        return file_name, "missing_image", None, None

    digest_hex = None
    if compute_hash:
        try:
            digest_hex = sha256_file(path)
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


def _save_gt_samples(
    documents: dict[str, dict],
    anns_by_split_image: dict[str, dict[int, list[dict]]],
    image_root: Path,
    samples_dir: Path,
    sample_count: int,
    seed: int,
) -> list[str]:
    if sample_count <= 0:
        return []
    samples_dir.mkdir(parents=True, exist_ok=True)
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


class _IssueLog:
    """검증 문제를 issues.csv 행 형식으로 모은다."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, check: str, split: str, file_name: str, ann_id: int | str, detail: str) -> None:
        self.rows.append(
            {
                "check": check,
                "split": split,
                "file_name": file_name,
                "ann_id": str(ann_id) if ann_id != "" else "",
                "detail": detail,
            }
        )


@dataclass
class _AnnotationScan:
    """COCO 검사에서 만든 색인과 분포 집계. 다음 검사 단계가 쓴다."""

    anns_by_split_image: dict[str, dict[int, list[dict]]] = field(default_factory=dict)
    images_by_split_name: dict[str, dict[str, dict]] = field(default_factory=dict)
    file_to_splits: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    unique_image_tasks: dict[str, ImageTask] = field(default_factory=dict)
    presence_rows: list[dict] = field(default_factory=list)
    count_rows: list[dict] = field(default_factory=list)
    size_rows: list[dict] = field(default_factory=list)
    split_summary: dict[str, dict] = field(default_factory=dict)


def _index_images(
    split: str,
    doc: dict,
    scan: _AnnotationScan,
    issues: _IssueLog,
    task_options: tuple[Path, bool, bool],
) -> dict[int, dict]:
    """이미지 ID와 파일명 중복을 검사하고 파일 검사 작업을 등록한다."""
    image_root, check_decode, compute_hash = task_options
    id_to_image: dict[int, dict] = {}
    name_to_image: dict[str, dict] = {}
    for img in doc.get("images", []):
        img_id = img["id"]
        fname = img["file_name"]
        if img_id in id_to_image:
            issues.add("duplicate_image_id", split, fname, "", f"image_id={img_id}")
        id_to_image[img_id] = img
        if fname in name_to_image:
            issues.add("duplicate_file_name", split, fname, "", "same split duplicate")
        name_to_image[fname] = img
        scan.file_to_splits[fname].add(split)
        if fname not in scan.unique_image_tasks:
            scan.unique_image_tasks[fname] = (
                image_root,
                fname,
                int(img["width"]),
                int(img["height"]),
                check_decode,
                compute_hash,
            )
    scan.images_by_split_name[split] = name_to_image
    return id_to_image


def _check_boxes(
    split: str, doc: dict, id_to_image: dict[int, dict], issues: _IssueLog
) -> tuple[dict[int, list[dict]], dict[str, list[float]]]:
    """라벨의 이미지 ID, category_id, bbox 범위를 검사한다(DV-2, DV-3)."""
    valid_cat_ids = {cat["id"] for cat in doc.get("categories", [])}
    anns_map: dict[int, list[dict]] = defaultdict(list)
    areas_by_bucket: dict[str, list[float]] = defaultdict(list)

    for ann in doc.get("annotations", []):
        ann_id = ann.get("id", "")
        img_id = ann.get("image_id")
        cat_id = ann.get("category_id")
        img = id_to_image.get(img_id)
        fname = img["file_name"] if img else ""

        if img is None:
            issues.add("unknown_image_id", split, "", ann_id, f"image_id={img_id}")
            continue
        if cat_id not in valid_cat_ids:
            issues.add("invalid_category_id", split, fname, ann_id, f"category_id={cat_id}")

        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            issues.add("invalid_bbox", split, fname, ann_id, f"bbox={bbox!r}")
            continue
        x, y, w, h = (float(v) for v in bbox)
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            issues.add("invalid_bbox", split, fname, ann_id, f"non-finite bbox={bbox!r}")
            continue
        if w <= 0.0 or h <= 0.0:
            issues.add("non_positive_bbox", split, fname, ann_id, f"w={w}, h={h}")
        img_w, img_h = float(img["width"]), float(img["height"])
        eps = 1e-2
        if x < -eps or y < -eps or x + w > img_w + eps or y + h > img_h + eps:
            issues.add(
                "out_of_bounds_bbox",
                split,
                fname,
                ann_id,
                f"bbox={[x, y, w, h]} outside {int(img_w)}x{int(img_h)}",
            )

        anns_map[img_id].append(ann)
        area = float(ann.get("area", w * h))
        areas_by_bucket[size_bucket(area)].append(area)
    return anns_map, areas_by_bucket


def _record_distribution(
    split: str,
    doc: dict,
    anns_map: dict[int, list[dict]],
    areas_by_bucket: dict[str, list[float]],
    scan: _AnnotationScan,
) -> None:
    """분할별 배경 이미지 비율, 이미지당 객체 수, 크기 분포를 집계한다(DV-5)."""
    total_images = len(doc.get("images", []))
    counts = [len(anns_map.get(img["id"], [])) for img in doc.get("images", [])]
    negatives = sum(c == 0 for c in counts)
    positives = total_images - negatives
    total_boxes = sum(counts)

    presence = {
        "images": total_images,
        "positive": positives,
        "negative": negatives,
        "negative_ratio": round(negatives / total_images, 4) if total_images else 0.0,
        "boxes": total_boxes,
    }
    scan.presence_rows.append({"split": split, **presence})

    bucket_counter = Counter(count_bucket(c) for c in counts)
    for bucket in ("0", "1", "2-5", "6-9", "10+"):
        n = bucket_counter[bucket]
        scan.count_rows.append(
            {
                "split": split,
                "count_bucket": bucket,
                "images": n,
                "ratio": round(n / total_images, 4) if total_images else 0.0,
            }
        )

    for bucket in ("small", "medium", "large"):
        vals = sorted(areas_by_bucket[bucket])
        scan.size_rows.append(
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
    scan.split_summary[split] = {
        **presence,
        "max_boxes_per_image": max(counts, default=0),
        "median_boxes_per_image": _quantile([float(c) for c in sorted_counts], 0.50),
        "size_buckets": {
            bucket: len(areas_by_bucket[bucket]) for bucket in ("small", "medium", "large")
        },
    }


def _check_annotations(
    documents: dict[str, dict],
    issues: _IssueLog,
    task_options: tuple[Path, bool, bool],
) -> _AnnotationScan:
    """분할마다 COCO 구조를 검사하고 분포를 집계한다(DV-2, DV-3, DV-5)."""
    scan = _AnnotationScan()
    for split, doc in documents.items():
        id_to_image = _index_images(split, doc, scan, issues, task_options)
        anns_map, areas_by_bucket = _check_boxes(split, doc, id_to_image, issues)
        scan.anns_by_split_image[split] = anns_map
        _record_distribution(split, doc, anns_map, areas_by_bucket, scan)
    return scan


def _check_manifest(
    manifest_rows: list[dict],
    documents: dict[str, dict],
    scan: _AnnotationScan,
    issues: _IssueLog,
) -> dict[str, dict[str, set[str]]]:
    """manifest.csv와 COCO의 1:1 대응을 검사한다(DV-4).

    누출 검사에 쓸 장소, 카메라, 촬영 묶음별 분할을 돌려준다.
    """
    groups: dict[str, dict[str, set[str]]] = {
        "location": defaultdict(set),
        "camera": defaultdict(set),
        "capture_group": defaultdict(set),
    }
    if not manifest_rows:
        return groups

    manifest_keys: set[tuple[str, str]] = set()
    for row in manifest_rows:
        split = row.get("split", "")
        fname = row.get("file_name", "")
        if split not in documents:
            continue
        key = (split, fname)
        if key in manifest_keys:
            issues.add("manifest_duplicate", split, fname, "", "duplicate row in manifest.csv")
        manifest_keys.add(key)

        img = scan.images_by_split_name[split].get(fname)
        if img is None:
            issues.add("manifest_only", split, fname, "", "not in COCO annotations")
        else:
            expected_persons = row.get("num_persons")
            actual_persons = len(scan.anns_by_split_image[split].get(img["id"], []))
            if expected_persons not in (None, "") and int(expected_persons) != actual_persons:
                issues.add(
                    "manifest_person_count_mismatch",
                    split,
                    fname,
                    "",
                    f"manifest={expected_persons}, coco={actual_persons}",
                )

        loc = (row.get("location") or "").strip()
        if loc:
            groups["location"][loc].add(split)
        cam = (row.get("camera") or "").strip()
        if cam:
            groups["camera"][cam].add(split)
        vid = (row.get("video_id") or "").strip()
        if vid:
            cg = capture_group(vid, strict=False)
            if cg:
                groups["capture_group"][cg].add(split)

    for split, name_map in scan.images_by_split_name.items():
        for fname in name_map:
            if (split, fname) not in manifest_keys:
                issues.add("coco_only", split, fname, "", "missing from manifest.csv")
    return groups


def _record_leaks(
    file_to_splits: dict[str, set[str]],
    groups: dict[str, dict[str, set[str]]],
    issues: _IssueLog,
) -> None:
    """두 분할 이상에 나온 파일명, 장소, 카메라, 촬영 묶음을 기록한다(DV-6)."""
    for fname, split_set in sorted(file_to_splits.items()):
        if len(split_set) > 1:
            issues.add("leakage_file_name", ",".join(sorted(split_set)), fname, "", "cross-split")
    for kind, values in groups.items():
        for value, split_set in sorted(values.items()):
            if len(split_set) > 1:
                issues.add(
                    f"leakage_{kind}", ",".join(sorted(split_set)), "", "", f"{kind}={value}"
                )


def _check_image_files(
    scan: _AnnotationScan, issues: _IssueLog, workers: int
) -> tuple[int, dict[str, list[str]]]:
    """이미지 파일의 존재, 디코딩, 크기를 검사한다(DV-1). 내용 해시별 파일명을 돌려준다."""
    logger.info("이미지 파일 검사 시작: %d장 (workers=%d)", len(scan.unique_image_tasks), workers)
    content_hashes: dict[str, list[str]] = defaultdict(list)
    image_checked = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for fname, err, digest_hex, actual_size in pool.map(
            _inspect_image_file, scan.unique_image_tasks.values()
        ):
            image_checked += 1
            split_label = ",".join(sorted(scan.file_to_splits[fname]))
            if err == "missing_image":
                issues.add("missing_image", split_label, fname, "", "file does not exist")
            elif err == "corrupt_image":
                issues.add("corrupt_image", split_label, fname, "", "cannot open or decode")
            elif err == "size_mismatch":
                exp = scan.unique_image_tasks[fname]
                issues.add(
                    "size_mismatch",
                    split_label,
                    fname,
                    "",
                    f"expected={exp[2]}x{exp[3]}, actual={actual_size[0]}x{actual_size[1]}",
                )
            if digest_hex is not None:
                content_hashes[digest_hex].append(fname)
    return image_checked, content_hashes


def _record_duplicate_content(
    content_hashes: dict[str, list[str]],
    file_to_splits: dict[str, set[str]],
    issues: _IssueLog,
) -> tuple[int, int]:
    """내용이 같은 이미지 묶음을 기록한다(DV-7). 반환: (분할 안 묶음 수, 분할 간 묶음 수)."""
    within = 0
    cross = 0
    for digest_hex, fnames in sorted(content_hashes.items()):
        if len(fnames) <= 1:
            continue
        sorted_names = sorted(fnames)
        sp_set = {sp for fn in sorted_names for sp in file_to_splits[fn]}
        if len(sp_set) > 1:
            cross += 1
            check_name = "cross_split_duplicate_content"
        else:
            within += 1
            check_name = "duplicate_content"
        issues.add(
            check_name,
            ",".join(sorted(sp_set)),
            sorted_names[0],
            "",
            f"sha256={digest_hex[:12]} count={len(sorted_names)} others={sorted_names[1:4]}",
        )
    return within, cross


def _write_tables(directory: Path, issues: _IssueLog, scan: _AnnotationScan) -> None:
    """issues.csv와 분포 CSV 3개를 쓴다(DV-8)."""
    write_csv(directory / "issues.csv", ISSUE_FIELDS, issues.rows)
    write_csv(
        directory / "stats" / "presence.csv",
        ("split", "images", "positive", "negative", "negative_ratio", "boxes"),
        scan.presence_rows,
    )
    write_csv(
        directory / "stats" / "objects_per_image.csv",
        ("split", "count_bucket", "images", "ratio"),
        scan.count_rows,
    )
    write_csv(
        directory / "stats" / "size_distribution.csv",
        ("split", "size_bucket", "boxes", "ratio", "area_p10", "area_p50", "area_p90"),
        scan.size_rows,
    )


def validate_dataset(
    dataset_dir: Path,
    output_dir: Path,
    *,
    splits: Sequence[str] = ("train", "val", "test"),
    sample_count: int = 0,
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

    metadata = read_dataset_metadata(dataset_dir)
    image_root = (
        Path(image_root_override)
        if image_root_override is not None
        else resolve_image_root(dataset_dir, metadata)
    )

    documents, manifest_rows, inputs_hash = read_dataset_inputs(dataset_dir, splits)

    # 검사 순서가 issues.csv의 행 순서를 정한다.
    issues = _IssueLog()
    task_options = (image_root, check_image_decode, check_content_duplicates)
    scan = _check_annotations(documents, issues, task_options)
    groups = _check_manifest(manifest_rows, documents, scan, issues)
    _record_leaks(scan.file_to_splits, groups, issues)
    image_checked, content_hashes = _check_image_files(scan, issues, workers)
    dup_groups_within, dup_groups_cross = _record_duplicate_content(
        content_hashes, scan.file_to_splits, issues
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as staging:
        temporary = Path(staging)
        _write_tables(temporary, issues, scan)
        saved_samples = _save_gt_samples(
            documents, scan.anns_by_split_image, image_root, temporary / "samples", sample_count, seed
        )

        issue_counts = dict(sorted(Counter(row["check"] for row in issues.rows).items()))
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
                "total_issues": len(issues.rows),
                "issue_counts": issue_counts,
                "passed_critical": not any(k in CRITICAL_CHECKS for k in issue_counts),
            },
            "splits": scan.split_summary,
            "samples": saved_samples,
        }
        write_json(temporary / "report.json", report)

        # 같은 경로에 있는 검수 기록과 이전 미리보기는 보존한다.
        output_dir.mkdir(exist_ok=overwrite)
        for source in temporary.rglob("*"):
            if source.is_file():
                target = output_dir / source.relative_to(temporary)
                target.parent.mkdir(exist_ok=True)
                source.replace(target)
    logger.info(
        "데이터 검증 완료: %s (issues=%d, passed_critical=%s)",
        output_dir,
        len(issues.rows),
        report["checks"]["passed_critical"],
    )
    return report
