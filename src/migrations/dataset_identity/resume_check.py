"""격리된 다섯 학습 세션에서 실제 재개 준비와 체크포인트 상태를 검증한다."""

from pathlib import Path

import torch
from src.migrations.dataset_identity.isolated_runs import OUT, server

from data.execution import bind_training
from train.checks import check_dataset
from train.resume import prepare
from utils.file_io import read_json, sha256_file, write_json


def main():
    results = {}
    with server() as client:
        for path in sorted(Path("outputs/runs/detect").glob("*/run.json")):
            record = read_json(path)
            if record["kind"] != "train":
                continue
            before = sha256_file(path)
            folder = str(path.parent)
            with prepare(folder, [f"resume={folder}", "train.epochs=101"], Path.cwd()) as state:
                cfg = bind_training(state.config, Path.cwd(), state.record)
                yaml = Path(cfg["data_config_dir"]) / (cfg["data"] + ".yaml")
                dataset = check_dataset(yaml, Path(cfg["raw_dir"]))
                for split, sha in record["dataset"]["annotations"].items():
                    assert sha256_file(dataset / "annotations" / f"{split}.json") == sha
                assert cfg["model"]["id"] == record["model"]
                mid = record["mlflow"]["run_id"]
                assert client.get_run(mid).info.status == "FINISHED"
                ckpt = torch.load(state.checkpoint, weights_only=True, map_location="cpu")
                results[record["run_id"]] = {
                    "model": record["model"],
                    "mlflow": mid,
                    "checkpoint": state.sha256,
                    "epoch_index": ckpt.get("epoch"),
                    "step": ckpt.get("global_step"),
                    "optimizer_states": len((ckpt.get("optimizer") or {}).get("state", {})),
                    "attempts": len(record["resumes"]),
                }
                print(results[record["run_id"]], flush=True)
                del ckpt
            assert sha256_file(path) == before
    assert len(results) == 5
    write_json(OUT / "resume-check.json", results)


if __name__ == "__main__":
    main()
