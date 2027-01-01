"""vision-lab-v1 콘텐츠 검증. COCO 파일은 다시 직렬화하지 않는다."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from data.dataset_input import read_dataset_metadata, resolve_image_root
from utils.dataset_paths import SPLITS
from utils.file_io import sha256_file

SCHEME = "vision-lab-v1"


def digest(rows) -> str:
    return hashlib.sha256(
        json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def components(images, annotations, splits) -> dict:
    values = [digest(sorted(rows)) for rows in (images, annotations, splits)]
    return {
        "scheme": SCHEME,
        "algorithm": "sha256",
        "images": values[0],
        "annotations": values[1],
        "splits": values[2],
        "dataset": digest([SCHEME, *values]),
    }


def sample_id(row: dict) -> str:
    if row.get("sample_id"):
        return row["sample_id"]
    if row.get("media_type") == "video_frame":
        if not row.get("source_clip") or not row.get("mp4_index", "").isdigit():
            raise ValueError("영상 원본과 프레임 번호가 필요합니다.")
        return f"{row['source']}:{row['source_clip']}#{int(row['mp4_index'])}"
    # 기존 정지 영상은 원본 기준 상대 경로가 축소 전후에도 같다.
    return row["file_name"]


def _manifest(path: Path, group_by: str | None):
    rows = {}
    groups = defaultdict(set)
    ids = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name, split = row["file_name"], row["split"]
            if not name or Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("잘못된 이미지 상대 경로")
            key = sample_id(row)
            if key in ids or name in rows or split not in SPLITS:
                raise ValueError(f"중복 샘플 또는 잘못된 분할: {name}")
            ids.add(key)
            if group_by:
                field = group_by
                if field == "source":
                    field = "video_id" if row.get("source") == "110" else "location"
                if not row.get(field):
                    raise ValueError(f"그룹 누락: {field}")
                groups[field, row[field].casefold()].add(split)
            size = (int(row["width"]), int(row["height"])) if row.get("width") else None
            boxes = int(row["num_persons"]) if row.get("num_persons") else None
            rows[name] = (key, split, size, boxes, row.get("image_sha256"))
    if not rows:
        raise ValueError("빈 manifest")
    return rows, groups


def _validate_coco(doc):
    classes = sorted((c["id"], c["name"]) for c in doc["categories"])
    ids = {c[0] for c in classes}
    images = {im["id"] for im in doc["images"]}
    if not classes or len(ids) != len(classes) or len(images) != len(doc["images"]):
        raise ValueError("COCO 이미지 또는 클래스 ID 오류")
    seen = set()
    counts = Counter()
    for ann in doc["annotations"]:
        if ann["image_id"] not in images or ann["category_id"] not in ids or ann["id"] in seen:
            raise ValueError("COCO 라벨 ID 또는 참조 오류")
        counts[ann["image_id"]] += 1
        seen.add(ann["id"])
    return classes, counts


def _stamp(path: Path):
    state = path.stat()
    return state.st_dev, state.st_ino, state.st_ctime_ns, state.st_mtime_ns, state.st_size


def _image(path: Path, checked=None):
    # 한 검증 실행 안에서만 같은 파일의 여러 참조에 실제 바이트 검사를 공유한다.
    key = _stamp(path)
    if checked is not None and key in checked:
        return checked[key]
    with Image.open(path) as im:
        size = im.size
    value = sha256_file(path), size
    if key != _stamp(path):
        raise ValueError("검사 중 이미지가 변경되었습니다.")
    if checked is not None:
        checked[key] = value
    return value


def frame_fingerprint(folder: Path, manifest: Path, prefix: str) -> dict:
    """미분할 프레임을 원본 영상과 인덱스에 연결한다. COCO와 분할은 비어 있다."""
    files = {p.relative_to(folder) for p in folder.rglob("*") if p.is_file()}
    samples = {}
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["media_type"] != "video_frame":
                continue
            name = Path(row["file_name"]).relative_to(prefix)
            uid = sample_id(row)
            if uid in samples or name not in files:
                raise ValueError("중복 프레임 또는 파일 누락")
            files.remove(name)
            sha, size = _image(folder / name)
            if size != (int(row["width"]), int(row["height"])):
                raise ValueError("프레임 해상도 불일치")
            samples[uid] = sha
    if files or not samples:
        raise ValueError("원본 영상과 대응되지 않는 프레임")
    return {
        "fingerprints": components(samples.items(), [], []),
        "manifest_sha256": sha256_file(manifest),
        "frames": len(samples),
        "parts": {},
    }


def fingerprint(
    folder: Path,
    *,
    root: Path | None = None,
    split: str | None = None,
    image_ids=None,
    class_map: dict | None = None,
    group_by: str | None = None,
    strict: bool = True,
    checked: dict | None = None,
) -> dict:
    """전체 또는 지정한 분할을 검증한다. 부분 추론은 사용한 COCO ID를 받는다."""
    if split is not None and split not in SPLITS:
        raise ValueError(f"잘못된 분할: {split}")
    selected = None
    if image_ids is not None:
        image_ids = list(image_ids)
        selected = set(image_ids)
        if not split or not selected or len(selected) != len(image_ids):
            raise ValueError("부분집합의 분할과 고유 ID가 필요합니다.")
    metadata = read_dataset_metadata(folder)
    if root is None:
        root = resolve_image_root(folder, metadata)
        if (folder / "images").is_symlink() and not (folder / "images").is_dir():
            raise FileNotFoundError("공유 이미지 링크가 끊겼습니다.")
    manifest = folder / "manifest.csv"
    # 과거 110의 manifest_sha256은 원본 목록을 가리키기도 한다.
    # 현재 목록은 독립적으로 계산해 릴리스 목록과 대조한다.
    manifest_hash = sha256_file(manifest)
    rows, groups = _manifest(manifest, group_by)
    available = [s for s in SPLITS if (folder / "annotations" / f"{s}.json").is_file()]
    if set(available) != {r[1] for r in rows.values()} or (split and split not in available):
        raise ValueError("COCO와 manifest의 분할 불일치")
    labels, images, assignments = [], [], []
    splits, counts, annotation_hashes = {}, {}, {}
    hashes = {}
    duplicates = 0
    classes = None
    max_side = 0
    for part in available:
        if split and part != split:
            continue
        relative = f"annotations/{part}.json"
        raw = (folder / relative).read_bytes()
        annotation_hashes[part] = hashlib.sha256(raw).hexdigest()
        doc = json.loads(raw)
        del raw
        mapping, boxes = _validate_coco(doc)
        if classes is not None and classes != mapping:
            raise ValueError("분할 사이 클래스 매핑 불일치")
        classes = mapping
        if class_map and not set(class_map.values()) <= {c[0] for c in classes}:
            raise ValueError("평가 클래스 매핑 오류")
        local, assigned, id_map = [], [], []
        for im in doc["images"]:
            name = im["file_name"]
            row = rows.pop(name, None)
            if not row or row[1] != part:
                raise ValueError(f"COCO와 manifest 불일치: {name}")
            key, _, size, count, sha = row
            if count is not None and count != boxes[im["id"]]:
                raise ValueError(f"라벨 수 불일치: {name}")
            if selected is not None and im["id"] not in selected:
                continue
            value, actual = _image(root / name, checked)
            if sha and sha != value:
                raise ValueError(f"이미지 해시 불일치: {name}")
            if actual != (im["width"], im["height"]) or (size and size != actual):
                raise ValueError(f"이미지 크기 불일치: {name}")
            max_side = max(max_side, *actual)
            duplicates += hashes.setdefault(value, part) != part
            local.append((key, value))
            assigned.append((key, part))
            id_map.append((key, im["id"]))
        if not local or selected is not None and len(local) != len(selected):
            raise ValueError("비어 있거나 존재하지 않는 평가 이미지 ID")
        label_hash = annotation_hashes[part]
        if selected is not None and len(selected) < len(doc["images"]):
            # 부분 평가만 선택한 COCO 레코드를 사용한다. 원본 파일 해시도 별도로 남긴다.
            label_hash = digest(
                [
                    "coco-subset-v1",
                    [i for i in doc["images"] if i["id"] in selected],
                    [a for a in doc["annotations"] if a["image_id"] in selected],
                    doc["categories"],
                ]
            )
        label = (relative, label_hash)
        labels.append(label)
        images.extend(local)
        assignments.extend(assigned)
        counts[part] = len(local)
        part_hash = components(local, [label], assigned)
        # 같은 COCO 파일에서도 실제로 평가한 이미지와 클래스 투영을 구분한다.
        part_hash["input"] = digest(
            [
                SCHEME,
                part_hash["dataset"],
                sorted(id_map),
                classes,
                sorted((str(k), v) for k, v in (class_map or {}).items()),
            ]
        )
        splits[part] = part_hash
        del doc
    if any(not split or r[1] == split for r in rows.values()):
        raise ValueError("COCO에 없는 manifest 샘플")
    leaks = sum(len(v) > 1 for v in groups.values())
    if strict and (duplicates or leaks):
        raise ValueError(f"분할 간 이미지 중복 {duplicates}건, 그룹 중복 {leaks}건")
    return {
        "fingerprints": components(images, labels, assignments),
        "parts": splits,
        "classes": classes,
        "counts": counts,
        "manifest_sha256": manifest_hash,
        "annotation_hashes": annotation_hashes,
        "max_side": max_side,
        "cross_split_images": duplicates,
        "cross_split_groups": leaks,
        "group_counts": dict(Counter(s for v in groups.values() for s in v)),
    }
