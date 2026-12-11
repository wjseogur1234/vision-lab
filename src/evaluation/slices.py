"""메타데이터 기반 Slice 평가 모듈 (TASK-06, SL-1~SL-6).

missing·unknown 값은 다른 값과 섞지 않고 별도 행으로 계산하며 비율을 기록한다.
"""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from evaluation.metrics import compute_coco_metrics, safe_prf1
from inference.schema import ImagePrediction
from utils.files import read_csv, write_csv

SLICE_FIELDS = (
    "slice_key",
    "slice_value",
    "images",
    "gt",
    "tp",
    "fp",
    "fn",
    "precision",
    "recall",
    "f1",
    "AP50",
    "AP50-95",
    "low_sample",
    "missing_share",
)

DEFAULT_SINGLE_KEYS = (
    "source",
    "presence",
    "density",
    "weather",
    "time_of_day",
    "crosswalk",
    "road_type",
    "light",
    "blocked",
    "resolution",
    "camera_kind",
    "location",
)

DEFAULT_COMPOSITE_KEYS = (
    ("weather", "time_of_day"),
    ("source", "presence"),
    ("source", "density"),
    ("road_type", "crosswalk"),
)

MISSING_TOKENS = {"missing", "unknown"}


def load_split_metadata(metadata_dir: Path, split: str) -> dict[str, dict]:
    """images.csv에서 특정 split의 행을 {file_name: row}로 읽는다."""
    images_csv = Path(metadata_dir) / "images.csv"
    if not images_csv.is_file():
        raise FileNotFoundError(f"메타데이터 images.csv가 없습니다: {images_csv}")
    return {row["file_name"]: row for row in read_csv(images_csv) if row.get("split") == split}


def _is_missing_value(value: str) -> bool:
    parts = value.split("+")
    return any(part in MISSING_TOKENS for part in parts)


def evaluate_slices(
    coco_doc: dict,
    predictions: Sequence[ImagePrediction],
    per_image_rows: Sequence[dict],
    metadata_by_file: dict[str, dict],
    *,
    single_keys: Sequence[str] = DEFAULT_SINGLE_KEYS,
    composite_keys: Sequence[Sequence[str]] = DEFAULT_COMPOSITE_KEYS,
    low_sample_threshold: int = 50,
    output_csv: Path | None = None,
) -> list[dict]:
    """메타데이터 값별·복합 조건별 정량 지표를 계산한다."""
    total_images = len(per_image_rows)
    per_image_by_file = {row["file_name"]: row for row in per_image_rows}

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in per_image_rows:
        fname = row["file_name"]
        meta = metadata_by_file.get(fname, {})
        for key in single_keys:
            val = str(meta.get(key) or "unknown")
            groups[(key, val)].append(row)
        for pair in composite_keys:
            comp_key = "+".join(pair)
            comp_val = "+".join(str(meta.get(k) or "unknown") for k in pair)
            groups[(comp_key, comp_val)].append(row)

    slice_rows: list[dict] = []
    # 키 순서를 유지하면서 값은 정렬한다
    ordered_keys = list(single_keys) + ["+".join(pair) for pair in composite_keys]
    key_rank = {k: i for i, k in enumerate(ordered_keys)}

    for slice_key, slice_value in sorted(
        groups.keys(), key=lambda item: (key_rank.get(item[0], 999), item[1])
    ):
        rows = groups[(slice_key, slice_value)]
        img_ids = {int(r["image_id"]) for r in rows}
        n_images = len(rows)
        n_gt = sum(int(r["gt"]) for r in rows)
        tp = sum(int(r["tp"]) for r in rows)
        fp = sum(int(r["fp"]) for r in rows)
        fn = sum(int(r["fn"]) for r in rows)
        precision, recall, f1 = safe_prf1(tp, fp, fn)

        coco_sub = compute_coco_metrics(coco_doc, predictions, image_ids_subset=img_ids)
        low_sample = n_images < low_sample_threshold or n_gt < low_sample_threshold
        missing_share = (
            round(n_images / total_images, 4)
            if (_is_missing_value(slice_value) and total_images > 0)
            else ""
        )

        slice_rows.append(
            {
                "slice_key": slice_key,
                "slice_value": slice_value,
                "images": n_images,
                "gt": n_gt,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "AP50": coco_sub["AP50"],
                "AP50-95": coco_sub["AP50-95"],
                "low_sample": "true" if low_sample else "false",
                "missing_share": missing_share,
            }
        )

    if output_csv is not None:
        write_csv(output_csv, SLICE_FIELDS, slice_rows, extrasaction="ignore")

    _ = per_image_by_file  # keep reference clarity
    return slice_rows


def _parse_optional_float(val: str | None) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _diff_opt(a: float | None, b: float | None) -> float | str:
    if a is None or b is None:
        return ""
    return round(b - a, 6)


def compute_slices_delta(
    slices_a_csv: Path,
    slices_b_csv: Path,
    output_csv: Path,
) -> list[dict]:
    """두 평가 Run의 slices.csv를 비교해 Δ(B - A) 표를 저장한다."""
    rows_a = {(r["slice_key"], r["slice_value"]): r for r in read_csv(slices_a_csv)}
    rows_b = {(r["slice_key"], r["slice_value"]): r for r in read_csv(slices_b_csv)}

    fields = (
        "slice_key",
        "slice_value",
        "images",
        "gt",
        "low_sample",
        "recall_a",
        "recall_b",
        "recall_delta",
        "precision_a",
        "precision_b",
        "precision_delta",
        "f1_a",
        "f1_b",
        "f1_delta",
        "AP50_a",
        "AP50_b",
        "AP50_delta",
        "AP50-95_a",
        "AP50-95_b",
        "AP50-95_delta",
        "fn_a",
        "fn_b",
        "fn_delta",
        "fp_a",
        "fp_b",
        "fp_delta",
    )

    out_rows: list[dict] = []
    for key, ra in rows_a.items():
        if key not in rows_b:
            continue
        rb = rows_b[key]
        rec_a, rec_b = _parse_optional_float(ra["recall"]), _parse_optional_float(rb["recall"])
        pre_a, pre_b = (
            _parse_optional_float(ra["precision"]),
            _parse_optional_float(rb["precision"]),
        )
        f1_a, f1_b = _parse_optional_float(ra["f1"]), _parse_optional_float(rb["f1"])
        ap50_a, ap50_b = _parse_optional_float(ra["AP50"]), _parse_optional_float(rb["AP50"])
        ap_a, ap_b = _parse_optional_float(ra["AP50-95"]), _parse_optional_float(rb["AP50-95"])
        fn_a, fn_b = int(ra["fn"]), int(rb["fn"])
        fp_a, fp_b = int(ra["fp"]), int(rb["fp"])

        out_rows.append(
            {
                "slice_key": ra["slice_key"],
                "slice_value": ra["slice_value"],
                "images": ra["images"],
                "gt": ra["gt"],
                "low_sample": ra["low_sample"],
                "recall_a": "" if rec_a is None else rec_a,
                "recall_b": "" if rec_b is None else rec_b,
                "recall_delta": _diff_opt(rec_a, rec_b),
                "precision_a": "" if pre_a is None else pre_a,
                "precision_b": "" if pre_b is None else pre_b,
                "precision_delta": _diff_opt(pre_a, pre_b),
                "f1_a": "" if f1_a is None else f1_a,
                "f1_b": "" if f1_b is None else f1_b,
                "f1_delta": _diff_opt(f1_a, f1_b),
                "AP50_a": "" if ap50_a is None else ap50_a,
                "AP50_b": "" if ap50_b is None else ap50_b,
                "AP50_delta": _diff_opt(ap50_a, ap50_b),
                "AP50-95_a": "" if ap_a is None else ap_a,
                "AP50-95_b": "" if ap_b is None else ap_b,
                "AP50-95_delta": _diff_opt(ap_a, ap_b),
                "fn_a": fn_a,
                "fn_b": fn_b,
                "fn_delta": fn_b - fn_a,
                "fp_a": fp_a,
                "fp_b": fp_b,
                "fp_delta": fp_b - fp_a,
            }
        )

    write_csv(output_csv, fields, out_rows)
    return out_rows
