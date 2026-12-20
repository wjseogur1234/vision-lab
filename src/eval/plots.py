"""학습·평가 곡선과 혼동 행렬을 그린다."""

import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_training_curves(run: Path) -> None:
    """검증한 에폭에 한해 검출 AP 곡선을 그린다."""
    for phase, metric, title, filename in (
        ("train", "train/loss", "Training loss", "loss_curve.png"),
        ("val", "metrics/mAP50-95", "Validation AP50-95", "val_ap_curve.png"),
    ):
        history = run / "metrics" / f"{phase}.jsonl"
        if not history.is_file():
            continue
        with history.open(encoding="utf-8") as stream:
            rows = (json.loads(line) for line in stream)
            points = [(r["epoch"], r[metric]) for r in rows if r.get(metric) is not None]
        if not points:
            continue
        folder = run / "artifacts/figures"
        folder.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 4), dpi=125, layout="constrained")
        ax.plot(*zip(*points), color="#116e76", marker="o" if len(points) < 25 else None)
        ax.set(xlabel="Epoch", ylabel=title, title=run.parent.name)
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(folder / filename)
        plt.close(fig)


def save_confusion_plot(folder: Path, fixed: dict) -> None:
    """행은 정답, 열은 예측이다. 객체 검출의 TN은 집계하지 않는다."""
    counts = [[fixed["tp"], fixed["fn"]], [fixed["fp"], None]]
    fig, ax = plt.subplots(figsize=(5, 4), dpi=130, layout="constrained")
    grid = [[v if v is not None else float("nan") for v in row] for row in counts]
    ax.imshow(grid, cmap="Blues", vmin=0)
    largest = max(fixed[k] for k in ("tp", "fp", "fn"))
    for i, row in enumerate(counts):
        for j, count in enumerate(row):
            text = f"{count:,}" if count is not None else "N/A"
            color = "white" if (count or 0) > largest * 0.55 else "#15334a"
            ax.text(j, i, text, color=color, ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], ["Person", "Background"])
    ax.set_yticks([0, 1], ["Person", "Background"])
    ax.set(xlabel="Prediction", ylabel="Ground truth", title="Confusion matrix")
    fig.savefig(folder / "confusion_matrix.png")
    plt.close(fig)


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
