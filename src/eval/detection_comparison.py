"""재추론 없이 저장한 검출 판정을 대조하고 이미지별 F1 변화를 산출한다."""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from eval.metrics import detection_summary
from eval.review_results import review_rows
from utils.file_io import read_csv, sha256_file


def verified_rows(run: Path, record: dict, metrics: dict, coco: dict) -> list[dict]:
    """GT·예측·매칭·CSV의 이미지 위치와 검출 수를 교차 검증한다."""
    images = {image["id"]: image for image in coco["images"]}
    if not images or len(images) != len(coco["images"]):
        raise ValueError("이미지 ID가 없거나 중복되었습니다.")
    if metrics["counts"]["images"] != len(images):
        raise ValueError("평가 이미지 수가 다릅니다.")
    annotations = defaultdict(dict)
    for ann in coco["annotations"]:
        idx = ann["image_id"]
        if idx not in images or ann["id"] in annotations[idx]:
            raise ValueError(f"정답 참조 오류: {idx}")
        annotations[idx][ann["id"]] = ann["bbox"]
    path = run / "per_image.csv"
    expected = record["per_image_sha256"]
    if not expected or sha256_file(path, len(expected)) != expected:
        raise ValueError("per_image.csv 해시 불일치")
    stored = read_csv(path)
    rows = {int(row["image_id"]): row for row in stored}
    if len(rows) != len(stored) or rows.keys() != images.keys():
        raise ValueError("이미지별 평가 ID 불일치")
    for idx, boxes in review_rows(run, record, images, annotations):
        row = rows[idx]
        counts = {key: len(boxes[key]) for key in ("tp", "fp", "fn")}
        counts.update(gt=len(annotations[idx]), pred=counts["tp"] + counts["fp"])
        if row["file_name"] != images[idx]["file_name"] or any(
            int(row[key]) != value for key, value in counts.items()
        ):
            raise ValueError(f"이미지별 판정 불일치: {idx}")
        row.update(counts)
        row["matched"] = {attrs["coco_id"] for _, attrs in boxes["tp"]}

    totals = {k: sum(row[k] for row in stored) for k in ("tp", "fp", "fn")}
    if any(metrics["fixed"].get(k) != v for k, v in detection_summary(**totals).items()):
        raise ValueError("고정 임계값의 판정 합계가 다릅니다.")
    if metrics["counts"]["gt_boxes"] != totals["tp"] + totals["fn"]:
        raise ValueError("정답 개수 불일치")
    if metrics["counts"]["predictions_fixed"] != totals["tp"] + totals["fp"]:
        raise ValueError("고정 임계값의 예측 개수 불일치")
    return stored


def _f1(row: dict) -> float | None:
    tp, fp, fn = (int(row[key]) for key in ("tp", "fp", "fn"))
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else None


def compare_images(
    per_image_a: Sequence[dict], per_image_b: Sequence[dict],
    *, max_improved: int, max_degraded: int,
) -> list[dict]:
    """정답이 있는 장면은 F1 변화, 배경은 FP 감소량을 사용한다."""
    if min(max_improved, max_degraded) < 0:
        raise ValueError("선택할 사례 수는 음수일 수 없습니다.")
    a = {int(row["image_id"]): row for row in per_image_a}
    b = {int(row["image_id"]): row for row in per_image_b}
    if a.keys() != b.keys() or len(a) != len(per_image_a) or len(b) != len(per_image_b):
        raise ValueError("비교 이미지 ID 누락 또는 중복")
    results = []
    for idx, left in sorted(a.items()):
        right = b[idx]
        if left["file_name"] != right["file_name"] or int(left["gt"]) != int(right["gt"]):
            raise ValueError(f"이미지 이름 또는 정답 개수 불일치: {idx}")
        gt = int(left["gt"])
        row = {"image_id": idx, "file_name": left["file_name"], "gt": gt}
        for key in ("tp", "fp", "fn"):
            row[f"{key}_a"] = int(left[key])
            row[f"{key}_b"] = int(right[key])
            row[f"delta_{key}"] = int(right[key]) - int(left[key])
        f1_a, f1_b = _f1(left), _f1(right)
        delta = f1_b - f1_a if gt else None
        score = delta if gt else -row["delta_fp"]
        found_a, found_b = left.get("matched", set()), right.get("matched", set())
        row.update(
            f1_a=f1_a if gt else None, f1_b=f1_b if gt else None, delta_f1=delta,
            basis="f1" if gt else "background_fp",
            category="improved" if score > 0 else "degraded" if score < 0 else "unchanged",
            gained_ids=sorted(found_b - found_a), lost_ids=sorted(found_a - found_b),
            rank=None,
        )
        results.append(row)
    for category, limit in (("improved", max_improved), ("degraded", max_degraded)):
        candidates = [row for row in results if row["category"] == category]
        candidates.sort(key=lambda row: (
            row["basis"] != "f1", -abs(row["delta_f1"] or 0),
            -abs(row["delta_fn"]), -abs(row["delta_fp"]), row["file_name"], row["image_id"],
        ))
        for rank, row in enumerate(candidates[:limit], 1):
            row["rank"] = rank
    return results
