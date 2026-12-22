"""평가에 사용할 COCO 라벨과 예측 파일을 읽고 이미지별 대응을 확인한다."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from infer.schema import ImagePrediction, read_predictions_jsonl
from tracking.layout import evaluation
from utils.dataset_paths import recorded_path
from utils.file_io import read_json, sha256_file


def read_run_predictions(run_dir: Path, record: dict) -> list[ImagePrediction]:
    """이전 실행에 해시가 있으면 저장된 길이만큼 SHA-256을 대조한다."""
    folder = evaluation(run_dir)
    path = folder / "predictions.json"
    if not path.is_file():
        path = folder / "predictions.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"예측 파일이 없습니다: {path}")
    expected = record.get("predictions_sha256")
    if expected and sha256_file(path, len(expected)) != expected:
        raise ValueError(f"예측 파일 해시 불일치: {path}")
    if path.suffix == ".json":
        return [ImagePrediction.from_dict(row) for row in read_json(path)]
    return read_predictions_jsonl(path)


def index_predictions(
    coco_doc: dict, predictions: Sequence[ImagePrediction], *, model_id: str
) -> dict[int, ImagePrediction]:
    """이미지마다 예측 한 행이 필요하다. 검출이 없으면 빈 목록을 허용한다."""
    names = {int(image["id"]): image["file_name"] for image in coco_doc["images"]}
    if len(names) != len(coco_doc["images"]):
        raise ValueError("COCO 라벨에 중복된 image_id가 있습니다.")
    indexed = {}
    for prediction in predictions:
        image_id = prediction.image_id
        if image_id in indexed:
            raise ValueError(f"예측에 중복된 image_id가 있습니다: {image_id}")
        if image_id not in names:
            raise ValueError(f"평가 분할에 없는 image_id입니다: {image_id}")
        if prediction.file_name != names[image_id]:
            raise ValueError(f"예측 파일명 불일치: image_id={image_id}")
        if prediction.model_id != model_id:
            raise ValueError(
                f"예측 모델 불일치: image_id={image_id}, {prediction.model_id} != {model_id}"
            )
        indexed[image_id] = prediction
    if len(indexed) != len(names):
        missing = len(names) - len(indexed)
        raise ValueError(f"예측 행 {missing}개 누락. inference.limit과 추론 결과를 확인하세요.")
    return indexed


def load_test_subsets(dataset_dir: Path, split: str) -> dict[str, dict] | None:
    """test 분할이면 test-*.json 출처별 COCO 문서를 읽는다."""
    if split != "test":
        return None
    ann_dir = Path(dataset_dir) / "annotations"
    subsets = {path.stem: read_json(path) for path in sorted(ann_dir.glob("test-*.json"))}
    return subsets or None


@dataclass(frozen=True)
class EvaluationInputs:
    run_dir: Path
    dataset_dir: Path
    split: str
    model_id: str
    coco: dict
    predictions: list[ImagePrediction]


def load_evaluation_inputs(
    run_dir: Path, repo_dir: Path, dataset_dir: Path, record: dict
) -> EvaluationInputs:
    """실행에 사용한 라벨과 예측을 읽는다."""
    annotation_path = recorded_path(record["annotation_file"], repo_dir)
    if not annotation_path.is_file():
        annotation_path = dataset_dir / "annotations" / f"{record['split']}.json"
    coco_doc = read_json(annotation_path)
    predictions = read_run_predictions(run_dir, record)
    return EvaluationInputs(
        run_dir=run_dir,
        dataset_dir=dataset_dir,
        split=str(record["split"]),
        model_id=str(record["model_id"]),
        coco=coco_doc,
        predictions=predictions,
    )
