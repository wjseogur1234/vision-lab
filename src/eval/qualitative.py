"""정성 평가: 사례 자동 선별, GT·예측 시각화, 두 모델 나란히 비교 (TASK-07, QL-1~QL-5).

review_cause는 사람이 검토해 적는다. 코드는 빈 값으로 둔다.
"""

import random
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from data.dataset_input import annotations_by_image
from infer.schema import ImagePrediction
from utils.file_io import write_csv
from utils.visualizer import (
    FN_COLOR,
    FP_COLOR,
    GT_COLOR,
    TP_COLOR,
    draw_gt_and_predictions,
    make_side_by_side,
    save_image,
)

CASE_FIELDS = (
    "case_type",
    "file_name",
    "image_id",
    "reason",
    "image_path",
    "review_cause",
    "review_note",
)

# (사례 유형, [(이미지별 결과 행, 선택 이유)])
CaseSelection = list[tuple[str, list[tuple[dict, str]]]]


def _render_single_case(
    image_path: Path,
    gts: Sequence[dict],
    pred_obj: ImagePrediction | None,
    match_rec: dict,
    title: str,
) -> Image.Image:
    with Image.open(image_path) as raw:
        img = raw.convert("RGB")

    missed_ids = {int(m["ann_id"]) for m in match_rec.get("missed", [])}
    gt_boxes = [
        {
            "bbox": ann["bbox"],
            "color": FN_COLOR if int(ann["id"]) in missed_ids else GT_COLOR,
        }
        for ann in gts
    ]

    dets = pred_obj.detections if pred_obj is not None else []
    pred_boxes = []
    for rec in match_rec.get("predictions", []):
        idx = int(rec["index"])
        if idx >= len(dets):
            continue
        is_tp = rec["result"] == "tp"
        pred_boxes.append(
            {
                "bbox": dets[idx].bbox,
                "label": "TP" if is_tp else "FP",
                "score": rec["score"],
                "color": TP_COLOR if is_tp else FP_COLOR,
            }
        )
    return draw_gt_and_predictions(img, gt_boxes, pred_boxes, title=title)


def _filter_rows(
    per_image_rows: Sequence[dict],
    metadata_by_file: dict[str, dict] | None,
    filter_key: str | None,
    filter_value: str | None,
) -> list[dict]:
    """메타데이터 값 하나로 검토 대상 이미지를 좁힌다. 조건이 없으면 모두 쓴다."""
    rows = list(per_image_rows)
    if filter_key and filter_value and metadata_by_file is not None:
        rows = [
            r
            for r in rows
            if str(metadata_by_file.get(r["file_name"], {}).get(filter_key)) == str(filter_value)
        ]
    return rows


def _top_by(rows: Sequence[dict], key: str, limit: int) -> list[dict]:
    """key 값이 큰 이미지부터 고른다. 값이 같으면 파일명 순서다."""
    return sorted(rows, key=lambda r: (-int(r[key]), r["file_name"]))[:limit]


def _low_tp_candidates(
    rows: Sequence[dict], match_by_img: dict[int, dict]
) -> tuple[list[tuple[float, str, dict]], list[tuple[float, str, dict]]]:
    """TP의 최소 IoU와 최소 신뢰도가 낮은 순서로 이미지를 정렬한다."""
    low_iou: list[tuple[float, str, dict]] = []
    low_conf: list[tuple[float, str, dict]] = []
    for r in rows:
        m = match_by_img.get(int(r["image_id"]), {})
        tp_recs = [p for p in m.get("predictions", []) if p["result"] == "tp"]
        if not tp_recs:
            continue
        low_iou.append((min(float(p["iou"]) for p in tp_recs), r["file_name"], r))
        low_conf.append((min(float(p["score"]) for p in tp_recs), r["file_name"], r))
    low_iou.sort(key=lambda item: (item[0], item[1]))
    low_conf.sort(key=lambda item: (item[0], item[1]))
    return low_iou, low_conf


def _tp_sample(rows: Sequence[dict], limit: int, seed: int) -> list[dict]:
    """정상 탐지 이미지를 seed로 고정해 뽑는다. 부족하면 TP가 있는 이미지에서 뽑는다."""
    clean_tp = sorted(
        [r for r in rows if int(r["tp"]) > 0 and int(r["fp"]) == 0 and int(r["fn"]) == 0],
        key=lambda r: r["file_name"],
    )
    if len(clean_tp) < limit:
        clean_tp = sorted([r for r in rows if int(r["tp"]) > 0], key=lambda r: r["file_name"])
    rng = random.Random(seed)
    return rng.sample(clean_tp, min(limit, len(clean_tp))) if clean_tp else []


def select_cases(
    per_image_rows: Sequence[dict],
    match_records: Sequence[dict],
    *,
    cases_per_type: int = 20,
    seed: int = 0,
    metadata_by_file: dict[str, dict] | None = None,
    filter_key: str | None = None,
    filter_value: str | None = None,
) -> CaseSelection:
    """정성 사례 6가지 유형을 고른다. 파일은 쓰지 않는다.

    반환: (사례 유형, [(이미지별 결과 행, 선택 이유)]) 목록. 유형 순서는 고정이다.
    """
    rows = _filter_rows(per_image_rows, metadata_by_file, filter_key, filter_value)
    match_by_img = {int(m["image_id"]): m for m in match_records}
    fn_heavy = _top_by([r for r in rows if int(r["fn"]) > 0], "fn", cases_per_type)
    fp_heavy = _top_by([r for r in rows if int(r["fp"]) > 0], "fp", cases_per_type)
    negative_fp = _top_by(
        [r for r in rows if r["is_negative"] == "true" and int(r["fp"]) > 0], "fp", cases_per_type
    )
    low_iou, low_conf = _low_tp_candidates(rows, match_by_img)
    tp_sample = _tp_sample(rows, cases_per_type, seed)
    return [
        ("fn_heavy", [(r, f"fn={r['fn']},gt={r['gt']},tp={r['tp']}") for r in fn_heavy]),
        ("fp_heavy", [(r, f"fp={r['fp']},pred={r['pred']},tp={r['tp']}") for r in fp_heavy]),
        ("negative_fp", [(r, f"neg_fp={r['fp']}") for r in negative_fp]),
        ("low_iou_tp", [(r, f"min_iou={iou:.4f}") for iou, _, r in low_iou[:cases_per_type]]),
        ("low_conf_tp", [(r, f"min_conf={sc:.4f}") for sc, _, r in low_conf[:cases_per_type]]),
        ("tp_sample", [(r, f"tp={r['tp']},fp={r['fp']},fn={r['fn']}") for r in tp_sample]),
    ]


def _render_cases(
    selections: CaseSelection,
    coco_doc: dict,
    predictions: Sequence[ImagePrediction],
    match_records: Sequence[dict],
    image_root: Path,
    output_dir: Path,
    model_id: str,
    save_images: bool,
) -> list[dict]:
    """고른 사례를 유형별 폴더에 그리고 cases.csv 행을 만든다. 이미지가 없으면 행만 남긴다."""
    if save_images:
        gt_by_img = annotations_by_image(coco_doc)
        pred_by_img = {int(p.image_id): p for p in predictions}
        match_by_img = {int(m["image_id"]): m for m in match_records}

    case_rows: list[dict] = []
    for case_type, items in selections:
        for rank, (row, reason) in enumerate(items, start=1):
            img_id = int(row["image_id"])
            fname = row["file_name"]
            img_path = image_root / fname
            rel_out = ""
            if save_images and img_path.is_file():
                rel_out = f"{case_type}/{rank:02d}_id{img_id}.jpg"
                title = f"{model_id} | {case_type} | {reason}"
                rendered = _render_single_case(
                    img_path,
                    gt_by_img.get(img_id, []),
                    pred_by_img.get(img_id),
                    match_by_img.get(img_id, {}),
                    title,
                )
                save_image(rendered, output_dir / rel_out)
            case_rows.append(
                {
                    "case_type": case_type,
                    "file_name": fname,
                    "image_id": img_id,
                    "reason": reason,
                    "image_path": rel_out,
                    "review_cause": "",
                    "review_note": "",
                }
            )
    return case_rows


def select_and_render_cases(
    coco_doc: dict,
    predictions: Sequence[ImagePrediction],
    per_image_rows: Sequence[dict],
    match_records: Sequence[dict],
    image_root: Path,
    output_dir: Path,
    *,
    model_id: str,
    save_images: bool = False,
    cases_per_type: int = 20,
    seed: int = 0,
    metadata_by_file: dict[str, dict] | None = None,
    filter_key: str | None = None,
    filter_value: str | None = None,
) -> list[dict]:
    """6가지 정성 사례를 선별하고 요청 시 JPG를 저장한다(eval-inference-architecture 5.3절)."""
    image_root = Path(image_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selections = select_cases(
        per_image_rows,
        match_records,
        cases_per_type=cases_per_type,
        seed=seed,
        metadata_by_file=metadata_by_file,
        filter_key=filter_key,
        filter_value=filter_value,
    )
    case_rows = _render_cases(
        selections, coco_doc, predictions, match_records, image_root, output_dir, model_id, save_images
    )
    write_csv(output_dir / "cases.csv", CASE_FIELDS, case_rows)
    return case_rows


def render_side_by_side_comparisons(
    coco_doc: dict,
    preds_a: Sequence[ImagePrediction],
    preds_b: Sequence[ImagePrediction],
    per_image_a: Sequence[dict],
    per_image_b: Sequence[dict],
    matches_a: Sequence[dict],
    matches_b: Sequence[dict],
    image_root: Path,
    output_dir: Path,
    *,
    label_a: str,
    label_b: str,
    save_images: bool = False,
    max_improved: int = 10,
    max_degraded: int = 10,
) -> list[dict]:
    """개선·저하 사례를 반환하고 요청 시 두 모델의 결과를 나란히 그린다."""
    image_root = Path(image_root)
    output_dir = Path(output_dir)
    if save_images:
        gt_by_img = annotations_by_image(coco_doc)
        pa_map = {int(p.image_id): p for p in preds_a}
        pb_map = {int(p.image_id): p for p in preds_b}
        ma_map = {int(m["image_id"]): m for m in matches_a}
        mb_map = {int(m["image_id"]): m for m in matches_b}
    ra_map = {int(r["image_id"]): r for r in per_image_a}
    rb_map = {int(r["image_id"]): r for r in per_image_b}

    scored: list[tuple[int, int, str, int]] = []
    for img_id, ra in ra_map.items():
        rb = rb_map.get(img_id)
        if rb is None:
            continue
        err_a = int(ra["fn"]) + int(ra["fp"])
        err_b = int(rb["fn"]) + int(rb["fp"])
        delta_err = err_b - err_a  # 음수면 B가 개선, 양수면 B가 저하
        fn_delta = int(rb["fn"]) - int(ra["fn"])
        if delta_err != 0:
            scored.append((delta_err, fn_delta, ra["file_name"], img_id))

    improved = sorted([x for x in scored if x[0] < 0], key=lambda x: (x[0], x[1], x[2]))[
        :max_improved
    ]
    degraded = sorted([x for x in scored if x[0] > 0], key=lambda x: (-x[0], -x[1], x[2]))[
        :max_degraded
    ]

    saved: list[dict] = []
    for tag, items in (("improved", improved), ("degraded", degraded)):
        for rank, (delta_err, fn_delta, fname, img_id) in enumerate(items, start=1):
            img_path = image_root / fname
            out_name = ""
            if save_images and img_path.is_file():
                ra, rb = ra_map[img_id], rb_map[img_id]
                title_a = f"{label_a} | TP={ra['tp']} FP={ra['fp']} FN={ra['fn']}"
                title_b = f"{label_b} | TP={rb['tp']} FP={rb['fp']} FN={rb['fn']}"
                left = _render_single_case(
                    img_path, gt_by_img.get(img_id, []), pa_map.get(img_id),
                    ma_map.get(img_id, {}), title_a,
                )
                right = _render_single_case(
                    img_path, gt_by_img.get(img_id, []), pb_map.get(img_id),
                    mb_map.get(img_id, {}), title_b,
                )
                combined = make_side_by_side(left, right)
                out_name = f"{tag}_{rank:02d}_id{img_id}.jpg"
                save_image(combined, output_dir / out_name)
            saved.append(
                {
                    "category": tag,
                    "image_id": img_id,
                    "file_name": fname,
                    "delta_error": delta_err,
                    "fn_delta": fn_delta,
                    "image_path": out_name,
                }
            )
    return saved
