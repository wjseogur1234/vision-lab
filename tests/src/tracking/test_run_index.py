"""실행명과 관계없이 run.json에서 상태와 데이터 버전을 읽는다."""

from tracking.run_index import build_index
from utils.file_io import read_csv, write_json


def test_lineage_links_both_inputs_and_rejects_ambiguous_ids(tmp_path):
    root = tmp_path / "runs/detect"
    train = {"kind": "train", "run_id": "t", "model": "model"}
    write_json(root / "training/run.json", train)
    write_json(root / "fine/run.json", {
        "kind": "eval", "run_id": "e1", "status": "failed",
        "source_model": {"run_id": "t", "checkpoint": "epoch.pt"},
    })
    write_json(root / "base/run.json", {"kind": "eval", "run_id": "e2"})
    write_json(root / "pair/run.json", {
        "kind": "compare", "run_id": "c",
        "source_models": {"run_a": {"evaluation_run_id": "e2"},
                          "run_b": {"evaluation_run_id": "e1"}},
    })
    build_index(root)
    page = tmp_path / "reports/lineage.md"
    first = page.read_text()
    training, other = first.split("## 사전 학습")
    assert "epoch.pt" in training and "failed" in training and "[C1 B](#c1)" in training
    assert "[C1 A](#c1)" in other and "../runs/detect/pair/run.json" in other
    assert "(lineage.md)" in (page.parent / "index.md").read_text()
    build_index(root)
    assert page.read_text() == first
    write_json(root / "duplicate/run.json", train)
    write_json(root / "another/run.json", {"kind": "eval", "run_id": "e2"})
    build_index(root)
    updated = page.read_text()
    assert updated.count("연결된 평가 없음") == 2
    assert "평가 연결 불가" in updated and "[C1 A]" not in updated


def test_run_index_separates_training_and_evaluation(tmp_path):
    train = tmp_path / "train/run-002__model"
    write_json(train / "run.json", {
        "provenance": {"model": "model", "dataset": "detect-person-all-640"},
        "execution": {"status": "completed"},
    })
    (train / "train.log").write_text("training")
    run = tmp_path / "eval/run-027__model__val__eval-ft"
    write_json(run / "run.json", {
        "dataset": "detect-person-all-640-2split-v2", "model_id": "model.run-002.best",
        "split": "val", "status": "completed", "experiment_status": "invalid",
    })
    (run / "execution.log").write_text("evaluating")
    for _ in range(2):
        index = build_index(tmp_path)
        assert "invalid" in index.read_text()
        evaluation, training = read_csv(tmp_path / "experiments.csv")
        assert evaluation["run_name"] == run.name
        assert evaluation["status"] == "invalid"
        assert training["run_name"] == train.name
        assert (tmp_path / training["record"]).samefile(train / "run.json")
        assert (tmp_path / evaluation["record"]).samefile(run / "run.json")
    assert {p.name for p in train.iterdir()} == {"train.log", "run.json"}


def test_index_uses_stage_directories_and_ignores_old_training_links(tmp_path):
    train = tmp_path / "train/model_dataset_baseline/2026-12-20_11-30_seed0"
    valid = tmp_path / "valid/model_dataset_eval/2026-12-20_13-30"
    for run, kind in ((train, "train"), (valid, "eval")):
        write_json(run / "metadata/run.json", {
            "experiment_name": run.parent.name, "run_kind": kind,
            "status": "completed", "split": "val" if kind == "eval" else "train",
        })
    (train / "run.json").symlink_to("metadata/run.json")
    (tmp_path / "train/run-002").symlink_to(train, target_is_directory=True)
    write_json(valid / "evaluation/metrics.json", {"fixed": {"f1": 0.75}})
    training, evaluation = read_csv(build_index(tmp_path))
    assert (tmp_path / training["record"]).parent.parent == train
    assert (tmp_path / evaluation["record"]).parent.parent == valid


def test_refresh_preserves_notes_and_indexes_model_source(tmp_path):
    notes = tmp_path / "EXPERIMENTS.md"
    notes.write_text("수기 분석")
    run = tmp_path / "2026-12-08-15-11-23-000000"
    write_json(run / "run.json", {
        "kind": "eval", "run_id": "eval-id", "splits": ["val"], "task": "detect",
        "dataset": {"name": "people"}, "mlflow": {"run_id": "tracking"},
        "source_model": {"run_id": "training", "checkpoint": "best.pt"},
    })
    [row] = read_csv(build_index(tmp_path))
    assert row["source_run_id"] == "training"
    assert row["source_checkpoint"] == "best.pt"
    assert row["mlflow_run_id"] == "tracking"
    assert row["dataset"] == "people"
    assert notes.read_text() == "수기 분석"
