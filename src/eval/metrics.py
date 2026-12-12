"""정량 평가 지표 계산 모듈 (TASK-04, EV-1~EV-10).

COCO AP(faster_coco_eval)와 고정 기준값 짝짓기(P/R/F1/TP/FP/FN), 신뢰도·IoU 스윕,
PR·F1 곡선, 혼동 행렬, 크기별 재현율, 음성 이미지 오탐을 계산한다.
"""

import contextlib
import io
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import matplotlib
import numpy as np
from faster_coco_eval import COCO, COCOeval_faster

from data.dataset_input import annotations_by_image
from data.metadata import size_bucket
from eval.inputs import index_predictions
from eval.schema import (
    CONF_SWEEP_FIELDS,
    CONFUSION_FIELDS,
    IOU_SWEEP_FIELDS,
    PER_IMAGE_FIELDS,
    PR_FIELDS,
)
from infer.schema import Detection, ImagePrediction
from tracking.schema import COCO_KEYS, COCO_SIZE_BY_KEY
from utils.boxes import compute_iou_matrix
from utils.file_io import write_csv, write_json, write_jsonl

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

DEFAULT_PR_POINTS = 101
DEFAULT_CONF_SWEEP = [round(0.10 + 0.05 * i, 2) for i in range(17)]
DEFAULT_IOU_SWEEP = [round(0.50 + 0.05 * i, 2) for i in range(10)]


def safe_prf1(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    """분모가 0이면 None을 반환한다(evaluation-protocol 6.1절)."""
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = None
    return (
        round(precision, 6) if precision is not None else None,
        round(recall, 6) if recall is not None else None,
        round(f1, 6) if f1 is not None else None,
    )


def detection_summary(tp: int, fp: int, fn: int) -> dict:
    """고정 기준값, 스윕, 환경별 평가에서 공통으로 쓰는 검출 지표다."""
    precision, recall, f1 = safe_prf1(tp, fp, fn)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def match_image(
    detections: Sequence[Detection],
    gt_annotations: Sequence[dict],
    *,
    conf_thres: float,
    iou_thres: float,
) -> tuple[list[dict], list[dict], int, int, int]:
    """이미지 1장의 예측과 GT를 탐욕적 1:1 짝짓기한다(evaluation-protocol 6.1절)."""
    filtered = [
        (orig_idx, det)
        for orig_idx, det in enumerate(detections)
        if det.score >= conf_thres
    ]
    filtered.sort(key=lambda pair: pair[1].score, reverse=True)

    gt_list = list(gt_annotations)
    num_p = len(filtered)
    num_g = len(gt_list)

    if num_p == 0:
        missed = [{"ann_id": int(ann["id"]), "best_iou": 0.0} for ann in gt_list]
        return [], missed, 0, 0, num_g

    if num_g == 0:
        pred_records = [
            {
                "index": orig_idx,
                "score": round(float(det.score), 4),
                "result": "fp",
                "iou": 0.0,
                "ann_id": None,
            }
            for orig_idx, det in filtered
        ]
        return pred_records, [], 0, num_p, 0

    pred_arr = np.asarray([det.bbox for _, det in filtered], dtype=np.float64)
    gt_arr = np.asarray([ann["bbox"] for ann in gt_list], dtype=np.float64)
    iou_mat = compute_iou_matrix(pred_arr, gt_arr)

    matched_gt = np.zeros(num_g, dtype=bool)
    pred_records: list[dict] = []
    tp = 0
    fp = 0

    for p_idx, (orig_idx, det) in enumerate(filtered):
        ious = iou_mat[p_idx]
        unmatched_ious = np.where(~matched_gt, ious, -1.0)
        best_g = int(np.argmax(unmatched_ious))
        best_iou = float(unmatched_ious[best_g])
        if best_iou >= iou_thres:
            matched_gt[best_g] = True
            tp += 1
            pred_records.append(
                {
                    "index": orig_idx,
                    "score": round(float(det.score), 4),
                    "result": "tp",
                    "iou": round(best_iou, 4),
                    "ann_id": int(gt_list[best_g]["id"]),
                }
            )
        else:
            fp += 1
            max_any_iou = float(np.max(ious)) if num_g > 0 else 0.0
            pred_records.append(
                {
                    "index": orig_idx,
                    "score": round(float(det.score), 4),
                    "result": "fp",
                    "iou": round(max_any_iou, 4),
                    "ann_id": None,
                }
            )

    missed: list[dict] = []
    for g_idx, ann in enumerate(gt_list):
        if not matched_gt[g_idx]:
            best_p_iou = float(np.max(iou_mat[:, g_idx])) if num_p > 0 else 0.0
            missed.append(
                {
                    "ann_id": int(ann["id"]),
                    "best_iou": round(best_p_iou, 4),
                }
            )

    fn = len(missed)
    return pred_records, missed, tp, fp, fn


def _clean_coco_stat(value: float) -> float | None:
    if value is None or value < 0.0 or np.isnan(value):
        return None
    return round(float(value), 6)


def compute_coco_metrics(
    coco_doc: dict,
    predictions: Sequence[ImagePrediction],
    *,
    image_ids_subset: set[int] | None = None,
) -> dict[str, float | None]:
    """faster_coco_eval로 COCO AP/AR 지표를 계산한다(maxDets=[1, 10, 100])."""
    if image_ids_subset is not None:
        images = [img for img in coco_doc["images"] if int(img["id"]) in image_ids_subset]
        annotations = [
            ann for ann in coco_doc["annotations"] if int(ann["image_id"]) in image_ids_subset
        ]
        sub_doc = {
            "images": images,
            "annotations": annotations,
            "categories": coco_doc["categories"],
        }
    else:
        sub_doc = coco_doc

    if not sub_doc["images"] or not sub_doc["annotations"]:
        return dict.fromkeys(COCO_KEYS)

    valid_ids = {int(img["id"]) for img in sub_doc["images"]}
    coco_dt_list: list[dict] = []
    for pred in predictions:
        if int(pred.image_id) not in valid_ids:
            continue
        for det in pred.detections:
            coco_dt_list.append(
                {
                    "image_id": int(pred.image_id),
                    "category_id": int(det.category_id),
                    "bbox": [float(v) for v in det.bbox],
                    "score": float(det.score),
                }
            )

    if not coco_dt_list:
        # 정답이 있는 구간은 0점이다. 정답이 없는 구간은 계산할 수 없다.
        sizes = {size_bucket(float(ann.get("area", 0))) for ann in sub_doc["annotations"]}
        return {
            key: 0.0 if size is None or size in sizes else None
            for key, size in COCO_SIZE_BY_KEY.items()
        }

    f_logger = logging.getLogger("faster_coco_eval")
    prev_level = f_logger.level
    f_logger.setLevel(logging.WARNING)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt = COCO(sub_doc)
            coco_dt = coco_gt.loadRes(coco_dt_list)
            evaluator = COCOeval_faster(coco_gt, coco_dt, iouType="bbox")
            evaluator.params.maxDets = [1, 10, 100]
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
            stats = evaluator.stats
    finally:
        f_logger.setLevel(prev_level)

    return {key: _clean_coco_stat(stats[i]) for i, key in enumerate(COCO_KEYS)}


class _ImageInputs(NamedTuple):
    image: dict
    annotations: list[dict]
    detections: Sequence[Detection]


def _group_gt_and_preds(
    coco_doc: dict,
    predictions: Sequence[ImagePrediction],
    image_ids_subset: set[int] | None = None,
    *,
    model_id: str | None = None,
) -> list[_ImageInputs]:
    """전체 평가에서는 예측을 검증한다. 개별 지표는 일부 이미지로도 계산한다."""
    if model_id is not None:
        indexed = index_predictions(coco_doc, predictions, model_id=model_id)
    else:
        indexed = {int(pred.image_id): pred for pred in predictions}
    gt_by_img = annotations_by_image(coco_doc)
    inputs = []
    for image in coco_doc["images"]:
        image_id = int(image["id"])
        if image_ids_subset is not None and image_id not in image_ids_subset:
            continue
        pred = indexed.get(image_id)
        detections = pred.detections if pred is not None else ()
        inputs.append(_ImageInputs(image, gt_by_img.get(image_id, []), detections))
    return inputs


def compute_fixed_metrics(
    coco_doc: dict,
    predictions: Sequence[ImagePrediction],
    *,
    conf_thres: float = 0.25,
    iou_thres: float = 0.50,
    image_ids_subset: set[int] | None = None,
) -> tuple[dict, dict, list[dict], list[dict]]:
    """고정 기준값(conf, iou)으로 전체 지표, 음성 오탐, 이미지별 표, 짝짓기 기록을 계산한다."""
    images = _group_gt_and_preds(coco_doc, predictions, image_ids_subset)
    return _fixed_metrics(images, conf_thres=conf_thres, iou_thres=iou_thres)


def _fixed_metrics(
    images: Sequence[_ImageInputs], *, conf_thres: float, iou_thres: float
) -> tuple[dict, dict, list[dict], list[dict]]:
    total_tp = 0
    total_fp = 0
    total_fn = 0
    neg_images = 0
    neg_fp_images = 0
    neg_fp_count = 0

    size_tp = {"small": 0, "medium": 0, "large": 0}
    size_total = {"small": 0, "medium": 0, "large": 0}

    per_image_rows: list[dict] = []
    match_records: list[dict] = []

    for img, gts, dets in images:
        img_id = int(img["id"])
        fname = str(img["file_name"])
        pred_recs, missed, tp, fp, fn = match_image(
            dets, gts, conf_thres=conf_thres, iou_thres=iou_thres
        )
        total_tp += tp
        total_fp += fp
        total_fn += fn

        matched_ann_ids = {rec["ann_id"] for rec in pred_recs if rec["result"] == "tp"}
        for ann in gts:
            area = float(ann.get("area", ann["bbox"][2] * ann["bbox"][3]))
            bucket = size_bucket(area)
            size_total[bucket] += 1
            if int(ann["id"]) in matched_ann_ids:
                size_tp[bucket] += 1

        is_neg = len(gts) == 0
        if is_neg:
            neg_images += 1
            if fp > 0:
                neg_fp_images += 1
                neg_fp_count += fp

        per_image_rows.append(
            {
                "image_id": img_id,
                "file_name": fname,
                "gt": len(gts),
                "pred": len(pred_recs),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "is_negative": "true" if is_neg else "false",
            }
        )
        match_records.append(
            {
                "file_name": fname,
                "image_id": img_id,
                "predictions": pred_recs,
                "missed": missed,
            }
        )

    recall_small = (
        round(size_tp["small"] / size_total["small"], 6) if size_total["small"] > 0 else None
    )
    recall_medium = (
        round(size_tp["medium"] / size_total["medium"], 6) if size_total["medium"] > 0 else None
    )

    fixed = {
        "conf": float(conf_thres),
        "iou": float(iou_thres),
        **detection_summary(total_tp, total_fp, total_fn),
        "recall_small": recall_small,
        "recall_medium": recall_medium,
    }
    negatives = {
        "images": neg_images,
        "fp_images": neg_fp_images,
        "fp": neg_fp_count,
    }
    return fixed, negatives, per_image_rows, match_records


def _aggregate_counts(
    images: Sequence[_ImageInputs],
    *,
    conf_thres: float,
    iou_thres: float,
) -> tuple[int, int, int]:
    total_tp = 0
    total_fp = 0
    total_fn = 0
    for _, gts, dets in images:
        _, _, tp, fp, fn = match_image(dets, gts, conf_thres=conf_thres, iou_thres=iou_thres)
        total_tp += tp
        total_fp += fp
        total_fn += fn
    return total_tp, total_fp, total_fn


def compute_pr_curve(
    coco_doc: dict,
    predictions: Sequence[ImagePrediction],
    *,
    iou_thres: float = 0.50,
    num_points: int = DEFAULT_PR_POINTS,
) -> list[dict]:
    """모든 예측을 score 내림차순으로 정렬해 IoU 기준 PR 곡선(101점 보간)을 계산한다."""
    images = _group_gt_and_preds(coco_doc, predictions)
    return _pr_curve(images, iou_thres=iou_thres, num_points=num_points)


def _pr_curve(
    images: Sequence[_ImageInputs], *, iou_thres: float, num_points: int
) -> list[dict]:
    total_gt = sum(len(item.annotations) for item in images)

    scored_matches: list[tuple[float, int]] = []
    for _, gts, dets in images:
        recs, _, _, _, _ = match_image(dets, gts, conf_thres=0.0, iou_thres=iou_thres)
        for rec in recs:
            scored_matches.append((float(rec["score"]), 1 if rec["result"] == "tp" else 0))

    if total_gt == 0 or not scored_matches:
        return [
            {
                "recall": round(i / (num_points - 1), 4),
                "precision": 0.0 if total_gt > 0 else "",
                "score": "",
            }
            for i in range(num_points)
        ]

    scored_matches.sort(key=lambda pair: pair[0], reverse=True)
    scores = np.asarray([s for s, _ in scored_matches], dtype=np.float64)
    tps = np.asarray([t for _, t in scored_matches], dtype=np.float64)
    cum_tp = np.cumsum(tps)
    cum_fp = np.cumsum(1.0 - tps)

    recalls = cum_tp / float(total_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # 단조 감소 envelope(COCO 방식)
    mprec = np.maximum.accumulate(precisions[::-1])[::-1]

    rows: list[dict] = []
    for i in range(num_points):
        r_target = i / (num_points - 1)
        idx = int(np.searchsorted(recalls, r_target, side="left"))
        if idx < len(mprec):
            rows.append(
                {
                    "recall": round(r_target, 4),
                    "precision": round(float(mprec[idx]), 6),
                    "score": round(float(scores[idx]), 4),
                }
            )
        else:
            rows.append({"recall": round(r_target, 4), "precision": 0.0, "score": ""})
    return rows


def compute_sweeps(
    coco_doc: dict,
    predictions: Sequence[ImagePrediction],
    *,
    conf_fixed: float = 0.25,
    iou_match: float = 0.50,
    conf_grid: Sequence[float] = DEFAULT_CONF_SWEEP,
    iou_grid: Sequence[float] = DEFAULT_IOU_SWEEP,
    override_best_conf: float | None = None,
) -> tuple[list[dict], list[dict], dict]:
    """신뢰도 스윕, IoU 스윕, best_conf 지표를 계산한다."""
    images = _group_gt_and_preds(coco_doc, predictions)
    return _sweeps(
        images,
        conf_fixed=conf_fixed,
        iou_match=iou_match,
        conf_grid=conf_grid,
        iou_grid=iou_grid,
        override_best_conf=override_best_conf,
    )


def _sweeps(
    images: Sequence[_ImageInputs],
    *,
    conf_fixed: float,
    iou_match: float,
    conf_grid: Sequence[float],
    iou_grid: Sequence[float],
    override_best_conf: float | None,
) -> tuple[list[dict], list[dict], dict]:
    # 두 스윕과 검증 분할의 기준값이 겹쳐도 같은 짝짓기는 한 번만 한다.
    summaries: dict[tuple[float, float], dict] = {}

    def scores(conf: float, iou: float) -> dict:
        key = (conf, iou)
        if key not in summaries:
            counts = _aggregate_counts(images, conf_thres=conf, iou_thres=iou)
            summaries[key] = detection_summary(*counts)
        return summaries[key]

    def confidence_row(conf: float) -> dict:
        return {"conf": round(conf, 4), **scores(conf, iou_match)}

    f1_conf_rows = [confidence_row(float(conf)) for conf in conf_grid]
    if override_best_conf is not None:
        best_conf_summary = {**confidence_row(float(override_best_conf)), "source": "val_fixed"}
    else:
        # 최대 F1, 같으면 낮은 conf 선택(evaluation-protocol 6.2절)
        best_row = max(
            f1_conf_rows,
            key=lambda row: (
                row["f1"] if row["f1"] is not None else -1.0,
                -float(row["conf"]),
            ),
        )
        best_conf_summary = {**best_row, "source": "sweep_max_f1"}

    iou_sweep_rows = [
        {"iou": round(float(iou), 4), **scores(conf_fixed, float(iou))} for iou in iou_grid
    ]
    return f1_conf_rows, iou_sweep_rows, best_conf_summary


def _save_curve_plots(
    curves_dir: Path,
    pr_rows: Sequence[dict],
    f1_conf_rows: Sequence[dict],
    iou_sweep_rows: Sequence[dict],
    model_id: str,
) -> None:
    curves_dir.mkdir(parents=True, exist_ok=True)

    # 1) PR curve
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=120)
    xs = [float(r["recall"]) for r in pr_rows if r["precision"] != ""]
    ys = [float(r["precision"]) for r in pr_rows if r["precision"] != ""]
    if xs:
        ax.plot(xs, ys, linewidth=2)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"PR Curve (IoU=0.50) — {model_id}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(curves_dir / "pr_curve.png")
    plt.close(fig)

    # 2) F1-Confidence curve
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=120)
    confs = [float(r["conf"]) for r in f1_conf_rows]
    f1s = [float(r["f1"]) if r["f1"] is not None else 0.0 for r in f1_conf_rows]
    ps = [float(r["precision"]) if r["precision"] is not None else 0.0 for r in f1_conf_rows]
    rs = [float(r["recall"]) if r["recall"] is not None else 0.0 for r in f1_conf_rows]
    ax.plot(confs, f1s, marker="o", markersize=3, label="F1")
    ax.plot(confs, ps, linestyle="--", label="Precision")
    ax.plot(confs, rs, linestyle=":", label="Recall")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"F1 / P / R vs Confidence (IoU=0.50) — {model_id}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(curves_dir / "f1_conf_curve.png")
    plt.close(fig)

    # 3) IoU sweep curve
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=120)
    ious = [float(r["iou"]) for r in iou_sweep_rows]
    f1s_i = [float(r["f1"]) if r["f1"] is not None else 0.0 for r in iou_sweep_rows]
    rs_i = [float(r["recall"]) if r["recall"] is not None else 0.0 for r in iou_sweep_rows]
    ax.plot(ious, f1s_i, marker="o", markersize=3, label="F1")
    ax.plot(ious, rs_i, linestyle=":", label="Recall")
    ax.set_xlim(0.48, 0.97)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("IoU Threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"F1 / Recall vs IoU — {model_id}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(curves_dir / "iou_sweep.png")
    plt.close(fig)


def evaluate_predictions(
    coco_doc: dict,
    predictions: Sequence[ImagePrediction],
    output_dir: Path,
    *,
    conditions: dict,
    model_id: str,
    conf_fixed: float = 0.25,
    iou_match: float = 0.50,
    conf_grid: Sequence[float] = DEFAULT_CONF_SWEEP,
    iou_grid: Sequence[float] = DEFAULT_IOU_SWEEP,
    override_best_conf: float | None = None,
    subset_docs: dict[str, dict] | None = None,
) -> tuple[dict, list[dict], list[dict]]:
    """전체 정량 평가를 수행하고 run 폴더 산출물을 저장한다."""
    images = _group_gt_and_preds(coco_doc, predictions, model_id=model_id)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    coco_metrics = compute_coco_metrics(coco_doc, predictions)
    fixed, negatives, per_image_rows, match_records = _fixed_metrics(
        images, conf_thres=conf_fixed, iou_thres=iou_match
    )
    f1_conf_rows, iou_sweep_rows, best_conf_summary = _sweeps(
        images,
        conf_fixed=conf_fixed,
        iou_match=iou_match,
        conf_grid=conf_grid,
        iou_grid=iou_grid,
        override_best_conf=override_best_conf,
    )
    pr_rows = _pr_curve(images, iou_thres=iou_match, num_points=DEFAULT_PR_POINTS)

    total_preds_all = sum(len(p.detections) for p in predictions)
    total_preds_fixed = sum(int(r["pred"]) for r in per_image_rows)

    metrics: dict = {
        "schema_version": 1,
        "conditions": {
            **conditions,
            "conf_fixed": float(conf_fixed),
            "iou_match": float(iou_match),
        },
        "counts": {
            "images": len(coco_doc.get("images", [])),
            "negative_images": negatives["images"],
            "gt_boxes": len(coco_doc.get("annotations", [])),
            "predictions_raw": total_preds_all,
            "predictions_fixed": total_preds_fixed,
        },
        "coco": coco_metrics,
        "fixed": fixed,
        "best_conf": best_conf_summary,
        "negatives": negatives,
    }

    if subset_docs:
        subsets_out: dict[str, dict] = {}
        for sub_name, sub_doc in sorted(subset_docs.items()):
            sub_ids = {int(img["id"]) for img in sub_doc.get("images", [])}
            sub_coco = compute_coco_metrics(sub_doc, predictions, image_ids_subset=sub_ids)
            sub_fixed, sub_neg, _, _ = compute_fixed_metrics(
                sub_doc,
                predictions,
                conf_thres=conf_fixed,
                iou_thres=iou_match,
                image_ids_subset=sub_ids,
            )
            subsets_out[sub_name] = {
                "images": len(sub_ids),
                "gt_boxes": len(sub_doc.get("annotations", [])),
                "coco": sub_coco,
                "fixed": sub_fixed,
                "negatives": sub_neg,
            }
        metrics["subsets"] = subsets_out

    # 파일 저장 (eval-inference-architecture 5.3절)
    write_json(output_dir / "metrics.json", metrics)
    write_csv(
        output_dir / "per_image.csv",
        PER_IMAGE_FIELDS,
        per_image_rows,
        extrasaction="ignore",
    )
    write_jsonl(output_dir / "matches.jsonl", match_records)

    cm_rows = [
        {"gt_class": "person", "pred_person": fixed["tp"], "pred_background": fixed["fn"]},
        {"gt_class": "background", "pred_person": fixed["fp"], "pred_background": ""},
    ]
    write_csv(
        output_dir / "confusion_matrix.csv",
        CONFUSION_FIELDS,
        cm_rows,
        extrasaction="ignore",
    )

    curves_dir = output_dir / "curves"
    write_csv(
        curves_dir / "pr.csv", PR_FIELDS, pr_rows, extrasaction="ignore"
    )
    write_csv(
        curves_dir / "f1_conf.csv",
        CONF_SWEEP_FIELDS,
        f1_conf_rows,
        extrasaction="ignore",
    )
    write_csv(
        curves_dir / "iou_sweep.csv",
        IOU_SWEEP_FIELDS,
        iou_sweep_rows,
        extrasaction="ignore",
    )
    _save_curve_plots(curves_dir, pr_rows, f1_conf_rows, iou_sweep_rows, model_id)

    return metrics, per_image_rows, match_records
