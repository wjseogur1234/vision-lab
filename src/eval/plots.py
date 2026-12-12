"""정량 평가 곡선을 그린다. 이 프로젝트에서 matplotlib을 쓰는 유일한 모듈이다."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_curve_plots(
    curves_dir: Path,
    pr_rows: Sequence[dict],
    f1_conf_rows: Sequence[dict],
    iou_sweep_rows: Sequence[dict],
    model_id: str,
) -> None:
    """PR, F1-신뢰도, IoU 스윕 곡선을 PNG로 저장한다."""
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
