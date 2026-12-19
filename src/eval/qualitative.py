"""정성 평가: 사례 자동 선별, 두 모델의 개선·저하 비교 (TASK-07, QL-1~QL-5).

review_cause는 사람이 검토해 적는다. 코드는 빈 값으로 둔다.
"""

import random
from collections.abc import Sequence
from pathlib import Path

from utils.file_io import write_csv

CASE_FIELDS = (
    "case_type",
    "file_name",
    "image_id",
    "reason",
    # 이미지를 그리지 않아 늘 비어 있다. 기존 CSV 형식을 유지하려고 남긴다.
    "image_path",
    "review_cause",
    "review_note",
)

# (사례 유형, [(이미지별 결과 행, 선택 이유)])
CaseSelection = list[tuple[str, list[tuple[dict, str]]]]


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


def write_cases(
    per_image_rows: Sequence[dict],
    match_records: Sequence[dict],
    output_dir: Path,
    *,
    cases_per_type: int = 20,
    seed: int = 0,
    metadata_by_file: dict[str, dict] | None = None,
    filter_key: str | None = None,
    filter_value: str | None = None,
) -> list[dict]:
    """검수할 사례를 선별해 CSV로 저장한다."""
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
    case_rows = [
        {
            "case_type": case_type,
            "file_name": row["file_name"],
            "image_id": int(row["image_id"]),
            "reason": reason,
            "image_path": "",
            "review_cause": "",
            "review_note": "",
        }
        for case_type, items in selections
        for row, reason in items
    ]
    write_csv(output_dir / "cases.csv", CASE_FIELDS, case_rows)
    return case_rows


def select_comparisons(
    per_image_a: Sequence[dict],
    per_image_b: Sequence[dict],
    *,
    max_improved: int = 10,
    max_degraded: int = 10,
) -> list[dict]:
    """두 평가의 FP와 FN 합계가 가장 많이 변한 사례를 고른다."""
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
        for delta_err, fn_delta, fname, img_id in items:
            saved.append(
                {
                    "category": tag,
                    "image_id": img_id,
                    "file_name": fname,
                    "delta_error": delta_err,
                    "fn_delta": fn_delta,
                    "image_path": "",
                }
            )
    return saved
