"""실행명과 관계없이 run.json에서 상태와 데이터 버전을 읽는다."""

from tracking.run_index import build_index
from utils.file_io import read_csv, write_json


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
        assert evaluation["run"] == "eval-027"
        assert evaluation["AP50-95"] == ""
        assert training["run"] == "train-002"
        assert (tmp_path / training["train_log"]).samefile(train / "train.log")
        assert (tmp_path / evaluation["execution_log"]).samefile(run / "execution.log")
    assert {p.name for p in train.iterdir()} == {"train.log", "run.json"}
