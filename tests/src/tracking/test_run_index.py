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
    write_json(tmp_path / "data/valid/dataset/report.json", {
        "dataset": "dataset", "splits": {"train": {"images": 20}, "val": {"images": 10}},
        "checks": {"duplicate_content_groups_cross_split": 0, "passed_critical": True},
    })
    review = tmp_path / "data/train/dataset/train-review-v1/reviewed.csv"
    review.parent.mkdir(parents=True)
    review.touch()

    index = build_index(tmp_path).read_text()
    assert "(data/valid/dataset/report.json)" in index
    assert "(data/train/dataset/train-review-v1/reviewed.csv)" in index
    training, evaluation = read_csv(tmp_path / "experiments.csv")
    assert tmp_path / training["folder"] == train
    assert tmp_path / evaluation["folder"] == valid
    assert evaluation["F1"] == "0.75"
