"""실행 저장에서 데이터셋별 색인까지 검증한다."""

from tracking.run_index import build_index
from utils.file_io import read_csv, write_json


def _evaluation(root, stamp, dataset, score, status="completed", conf=0.25):
    run = root / stamp
    write_json(run / "run.json", {
        "kind": "eval", "status": status, "model_id": "detector.best", "split": "val",
        "dataset": {"name": dataset, "version": "v1", "split_hash": "split1"},
        "annotation_sha256": "labels", "source_model": {"sha256": "checkpoint"},
        "protocol": {"evaluator": "test", "implementation_sha256": "code",
                     "faster_coco_eval": "1"},
    })
    write_json(run / "metrics.json", {
        "conditions": {
            "dataset": dataset, "split": "val", "dataset_hash": "v1", "split_hash": "split1",
            "imgsz": 640, "conf": 0.001, "iou": 0.6, "max_det": 300,
            "conf_fixed": conf, "iou_match": 0.5,
        },
        "counts": {"images": 10}, "coco": {"AP50-95": score, "AP50": score + 0.01}, "fixed": {},
    })


def test_report_grouping_and_latest_checkpoint(tmp_path):
    root = tmp_path / "runs/detect"
    reports = tmp_path / "reports"
    _evaluation(root, "01", "day", 0.45)
    _evaluation(root, "02", "night", 0.1)
    _evaluation(root, "03", "day", 0.42)
    _evaluation(root, "04", "day", 0.55, conf=0.5)
    _evaluation(root, "05", "day", 0.99, status="running")
    _evaluation(root, "06", "day", 0.98, status="invalid")
    _evaluation(root, "07", "day", 0.97, status="failed")
    build_index(root)
    board = (reports / "day/leaderboard.md").read_text()
    assert board.count("## val") == 2
    assert board.index("46.00%") < board.index("43.00%")
    assert all(status in board for status in ("running", "invalid", "failed"))
    assert all(x not in board for x in ("99.00%", "98.00%", "97.00%", "10.00%"))
    assert len(read_csv(reports / "day/summary.csv")) == 6
    first, other = read_csv(reports / "cross-dataset/generalization.csv")
    assert first["day@v1/split1/labels_AP50-95"] == "0.42"
    assert first["night@v1/split1/labels_AP50-95"] == "0.1"
    assert other["night@v1/split1/labels_AP50-95"] == ""
    _evaluation(root, "05", "day", 0.34)
    build_index(root)
    assert "running" not in (reports / "day/leaderboard.md").read_text()
    assert len(read_csv(reports / "day/summary.csv")) == 6


def test_report_preserves_manual_files_and_skips_missing_metrics(tmp_path):
    root = tmp_path / "runs/detect"
    reports = tmp_path / "reports"
    manual = reports / "custom/summary.csv"
    manual.parent.mkdir(parents=True)
    manual.write_text("manual")
    _evaluation(root, "01", "custom", 0.6)
    _evaluation(root, "02", "../outside", 0.6)
    _evaluation(root, "03", "day", 0.6)
    (root / "03/metrics.json").write_text("{")
    build_index(root)
    assert manual.read_text() == "manual"
    assert not (tmp_path / "outside").exists()
    assert "unavailable" in (reports / "day/leaderboard.md").read_text()


def test_report_comparison_delta(tmp_path):
    root = tmp_path / "runs/detect"
    write_json(root / "01/run.json", {
        "kind": "compare", "status": "completed", "split": "val", "dataset": "day",
    })
    write_json(root / "01/metrics.json", {
        "run_a": {"model_id": "original"}, "run_b": {"model_id": "adapted"},
        "conditions_matched": True, "conditions": {"dataset": "day", "split": "val"},
        "coco": {"AP50": {"delta": 0.15}, "AP50-95": {"delta": 0.1}},
        "fixed": {"recall": {"delta": -0.02}, "fp": {"delta": 3}, "fn": {"delta": -6}},
    })
    build_index(root)
    page = (tmp_path / "reports/day/comparison.md").read_text()
    assert "original → adapted | +15.00 | +10.00 | — | -2.00 | +3 | -6" in page
