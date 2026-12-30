"""가공 데이터셋의 메타데이터와 COCO 라벨을 읽는다."""

from collections.abc import Sequence
from pathlib import Path

from utils.file_io import read_csv, read_json, read_yaml, sha256_file


def read_dataset_metadata(dataset_dir: Path) -> dict:
    path = dataset_dir / "metadata.yaml"
    return (read_yaml(path) or {}) if path.is_file() else {}


def resolve_image_root(dataset_dir: Path, metadata: dict | None = None) -> Path:
    """데이터셋의 실제 이미지 루트 폴더를 찾는다."""
    dataset_dir = Path(dataset_dir)
    if metadata is None:
        metadata = read_dataset_metadata(dataset_dir)
    configured = metadata.get("image_root")
    if configured:
        candidate = Path(str(configured).replace("data/processed/full/", "data/processed/raw/"))
        if candidate.is_dir():
            return candidate
    images_dir = dataset_dir / "images"
    if images_dir.is_dir():
        return images_dir
    return Path("data/raw")


def read_coco_splits(
    dataset_dir: Path, splits: Sequence[str]
) -> tuple[dict[str, dict], dict[str, str]]:
    """요청한 분할의 COCO 문서와 입력 파일별 SHA-256 앞 12자리를 돌려준다."""
    documents = {}
    hashes = {}
    for split in splits:
        relative = f"annotations/{split}.json"
        path = dataset_dir / relative
        if not path.is_file():
            raise FileNotFoundError(f"{split} COCO JSON이 없습니다: {path}")
        hashes[relative] = sha256_file(path, 12)
        documents[split] = read_json(path)
    return documents, hashes


def read_dataset_inputs(
    dataset_dir: Path, splits: Sequence[str]
) -> tuple[dict[str, dict], list[dict], dict[str, str]]:
    """COCO 문서와 선택적 manifest.csv를 읽는다. 중복 행도 검증에 넘긴다."""
    documents, hashes = read_coco_splits(dataset_dir, splits)
    manifest = dataset_dir / "manifest.csv"
    if not manifest.is_file():
        return documents, [], hashes
    hashes[manifest.name] = sha256_file(manifest, 12)
    return documents, read_csv(manifest), hashes


def annotations_by_image(document: dict) -> dict[int, list[dict]]:
    """이미지별로 COCO 라벨을 원래 순서대로 묶는다."""
    groups: dict[int, list[dict]] = {}
    for ann in document.get("annotations", []):
        groups.setdefault(int(ann["image_id"]), []).append(ann)
    return groups
