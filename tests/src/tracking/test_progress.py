import pytest

from tracking.progress import epoch_row, sync_progress
from utils.file_io import read_jsonl, write_jsonl


def test_only_confirmed_coco_aliases_are_removed():
    raw = {
        "epoch": 1, "train/loss": 0.6, "metrics/mAP50-95": 0.25, "metrics/precision": 0.25,
        "metrics/precision(B)": 0.25, "metrics/AR100": 0.6, "metrics/recall": 0.8,
        "metrics/AR_max_det": 0.6, "metrics/max_det": 300,
    }
    row = epoch_row(raw)
    assert row["val_map50_95"] == 0.25
    assert row["val_ar100"] == row["val_ar_max_det"] == row["train_loss"] == 0.6
    assert row["val_recall"] == 0.8
    assert "val_precision" not in row and "val_precision_b" not in row
    raw["metrics/max_det"] = 100
    assert "val_ar_max_det" not in epoch_row(raw)


def test_progress_retries_never_overwrite_an_epoch(tmp_path):
    source = tmp_path / "metrics.jsonl"
    row = {"epoch": 1, "train/loss": 0.3}
    for _ in range(2):
        write_jsonl(source, [row])
        sync_progress(tmp_path)
        assert not source.exists()
    write_jsonl(source, [{"epoch": 2, "train/loss": 0.1, "metrics/mAP50": 0.5}])
    sync_progress(tmp_path)
    history = read_jsonl(tmp_path / "progress.json")
    assert history == [{"epoch": 1, "train_loss": 0.3}, {"epoch": 2, "train_loss": 0.1, "val_map50": 0.5}]
    write_jsonl(source, [{"epoch": 2, "train/loss": 0.9}])
    with pytest.raises(ValueError, match="에폭"):
        sync_progress(tmp_path)
    assert source.is_file() and read_jsonl(tmp_path / "progress.json") == history
