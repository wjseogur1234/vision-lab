"""정성 평가: 사례 자동 선별, GT·예측 시각화, 두 모델 나란히 비교 (TASK-07, QL-1~QL-5).

review_cause는 사람이 검토해 적는다. 코드는 빈 값으로 둔다.
"""

import csv
import random
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from inference.schema import ImagePrediction
from inference.visualize import (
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


def select_and_render_cases(
    coco_doc: dict,
    predictions: Sequence[ImagePrediction],
    per_image_rows: Sequence[dict],
    match_records: Sequence[dict],
    image_root: Path,
    output_dir: Path,
    *,
    model_id: str,
    cases_per_type: int = 20,
    seed: int = 0,
    metadata_by_file: dict[str, dict] | None = None,
    filter_key: str | None = None,
    filter_value: str | None = None,
) -> list[dict]:
    """6가지 정성 사례 유형을 자동 선별하고 이미지를 그린다(eval-inference-architecture 5.3절)."""
    image_root = Path(image_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gt_by_img: dict[int, list[dict]] = {}
    for ann in coco_doc.get("annotations", []):
        gt_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    pred_by_img = {int(p.image_id): p for p in predictions}
    match_by_img = {int(m["image_id"]): m for m in match_records}

    rows = list(per_image_rows)
    if filter_key and filter_value and metadata_by_file is not None:
        rows = [
            r
            for r in rows
            if str(metadata_by_file.get(r["file_name"], {}).get(filter_key)) == str(filter_value)
        ]

    # 1) fn_heavy
    fn_heavy = sorted(
        [r for r in rows if int(r["fn"]) > 0],
        key=lambda r: (-int(r["fn"]), r["file_name"]),
    )[:cases_per_type]

    # 2) fp_heavy
    fp_heavy = sorted(
        [r for r in rows if int(r["fp"]) > 0],
        key=lambda r: (-int(r["fp"]), r["file_name"]),
    )[:cases_per_type]

    # 3) negative_fp
    negative_fp = sorted(
        [r for r in rows if r["is_negative"] == "true" and int(r["fp"]) > 0],
        key=lambda r: (-int(r["fp"]), r["file_name"]),
    )[:cases_per_type]

    # 4) low_iou_tp & 5) low_conf_tp
    low_iou_candidates: list[tuple[float, str, dict]] = []
    low_conf_candidates: list[tuple[float, str, dict]] = []
    for r in rows:
        m = match_by_img.get(int(r["image_id"]), {})
        tp_recs = [p for p in m.get("predictions", []) if p["result"] == "tp"]
        if not tp_recs:
            continue
        min_iou = min(float(p["iou"]) for p in tp_recs)
        min_conf = min(float(p["score"]) for p in tp_recs)
        low_iou_candidates.append((min_iou, r["file_name"], r))
        low_conf_candidates.append((min_conf, r["file_name"], r))

    low_iou_candidates.sort(key=lambda item: (item[0], item[1]))
    low_conf_candidates.sort(key=lambda item: (item[0], item[1]))

    # 6) tp_sample (정상 탐지 표본, seed 0)
    clean_tp = sorted(
        [r for r in rows if int(r["tp"]) > 0 and int(r["fp"]) == 0 and int(r["fn"]) == 0],
        key=lambda r: r["file_name"],
    )
    if len(clean_tp) < cases_per_type:
        clean_tp = sorted([r for r in rows if int(r["tp"]) > 0], key=lambda r: r["file_name"])
    rng = random.Random(seed)
    tp_sample = rng.sample(clean_tp, min(cases_per_type, len(clean_tp))) if clean_tp else []

    selections: list[tuple[str, list[tuple[dict, str]]]] = [
        ("fn_heavy", [(r, f"fn={r['fn']},gt={r['gt']},tp={r['tp']}") for r in fn_heavy]),
        ("fp_heavy", [(r, f"fp={r['fp']},pred={r['pred']},tp={r['tp']}") for r in fp_heavy]),
        ("negative_fp", [(r, f"neg_fp={r['fp']}") for r in negative_fp]),
        (
            "low_iou_tp",
            [(r, f"min_iou={iou:.4f}") for iou, _, r in low_iou_candidates[:cases_per_type]],
        ),
        (
            "low_conf_tp",
            [(r, f"min_conf={sc:.4f}") for sc, _, r in low_conf_candidates[:cases_per_type]],
        ),
        ("tp_sample", [(r, f"tp={r['tp']},fp={r['fp']},fn={r['fn']}") for r in tp_sample]),
    ]

    case_rows: list[dict] = []
    for case_type, items in selections:
        type_dir = output_dir / case_type
        type_dir.mkdir(parents=True, exist_ok=True)
        for rank, (row, reason) in enumerate(items, start=1):
            img_id = int(row["image_id"])
            fname = row["file_name"]
            img_path = image_root / fname
            rel_out = f"{case_type}/{rank:02d}_id{img_id}.jpg"
            if img_path.is_file():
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

    with (output_dir / "cases.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CASE_FIELDS)
        writer.writeheader()
        writer.writerows(case_rows)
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
    max_improved: int = 10,
    max_degraded: int = 10,
) -> list[dict]:
    """두 모델의 동일 이미지 결과를 나란히 그린다(개선 상위 + 저하 상위)."""
    image_root = Path(image_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gt_by_img: dict[int, list[dict]] = {}
    for ann in coco_doc.get("annotations", []):
        gt_by_img.setdefault(int(ann["image_id"]), []).append(ann)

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
            if not img_path.is_file():
                continue
            ra, rb = ra_map[img_id], rb_map[img_id]
            title_a = f"{label_a} | TP={ra['tp']} FP={ra['fp']} FN={ra['fn']}"
            title_b = f"{label_b} | TP={rb['tp']} FP={rb['fp']} FN={rb['fn']}"
            left = _render_single_case(
                img_path, gt_by_img.get(img_id, []), pa_map.get(img_id), ma_map.get(img_id, {}), title_a
            )
            right = _render_single_case(
                img_path, gt_by_img.get(img_id, []), pb_map.get(img_id), mb_map.get(img_id, {}), title_b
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
