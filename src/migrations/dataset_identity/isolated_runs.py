"""복제된 MLflow와 로컬 실행에서 실제 학습·평가 진입점을 시험한다."""

import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from utils.file_io import read_json, read_yaml, sha256_file, write_json

URI = "http://127.0.0.1:5500"
TRAIN = "outputs/runs/detect/2026-12-08-15-11-23-000000"
EVAL = "outputs/runs/detect/2026-12-22-18-09-32-927870"
KEY = "full/aihub110-person/100k-long640-filtered-s2/v1"
OUT = Path("outputs/verification")


def guard():
    if not (
        Path("outputs/ISOLATED").read_text() == "b2242be"
        and {p.name for p in Path("/sys/class/net").iterdir()} == {"lo"}
        and os.statvfs("/app").f_flag & os.ST_RDONLY
        and not os.statvfs("/app/outputs").f_flag & os.ST_RDONLY
        and os.environ["MLFLOW_TRACKING_URI"] == URI
        and read_yaml(Path(TRAIN) / ".hydra/config.yaml")["tracking"]["uri"] == URI
    ):
        raise RuntimeError("원본 쓰기 차단 또는 복제 DB 확인 실패")


@contextmanager
def server():
    guard()
    OUT.mkdir(exist_ok=True)
    with (OUT / "server.log").open("a") as log:
        process = subprocess.Popen(
            [
                "mlflow",
                "server",
                "--backend-store-uri",
                "sqlite:////app/outputs/mlflow/mlflow.db",
                "--artifacts-destination",
                "/app/outputs/mlflow/artifacts",
                "--serve-artifacts",
                "--host",
                "127.0.0.1",
                "--port",
                "5500",
                "--workers",
                "1",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(90):
                if process.poll() is not None:
                    raise RuntimeError("복제 서버 시작 실패")
                try:
                    with urlopen(URI + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except URLError:
                    time.sleep(1)
            else:
                raise TimeoutError("복제 서버 준비 시간 초과")
            from mlflow import MlflowClient

            client = MlflowClient(tracking_uri=URI)
            for run in (TRAIN, EVAL):
                mid = read_json(Path(run) / "run.json")["mlflow"]["run_id"]
                assert client.get_run(mid).info.run_id == mid and client.list_artifacts(mid)
            yield client
        finally:
            process.terminate()
            process.wait(timeout=60)


def execute(stage, args):
    with (OUT / f"{stage}.log").open("w") as log:
        subprocess.run(["python", *args], stdout=log, stderr=subprocess.STDOUT, check=True)


def run(stage):
    with server() as client:
        if stage == "resume":
            import torch

            record = Path(TRAIN) / "run.json"
            before = read_json(record)
            checkpoint = Path(TRAIN) / "weights/last.pt"
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")
            assert state["optimizer"]["state"] and state["train_model"] and state["ema"]
            proof = {
                "checkpoint": sha256_file(checkpoint),
                "epoch_index": state["epoch"],
                "ema_updates": state["ema_updates"],
                "global_step": state.get("global_step"),
                "optimizer_states": len(state["optimizer"]["state"]),
                "attempts": len(before["resumes"]),
                "mlflow": before["mlflow"]["run_id"],
            }
            write_json(OUT / "start.json", proof)
            del state
            execute(
                stage,
                [
                    "scripts/train/run_training.py",
                    f"resume={TRAIN}",
                    "train.epochs=101",
                ],
            )
            after = read_json(record)
            last = after["resumes"][-1]
            assert last["checkpoint"]["sha256"] == proof["checkpoint"]
            assert len(after["resumes"]) == proof["attempts"] + 1
            assert last["start_epoch"] == 101 and last["execution"]["status"] == "completed"
            assert client.get_run(proof["mlflow"]).info.status == "FINISHED"
            write_json(OUT / "resume.json", last)
            return

        root = OUT / stage
        previous = set(root.glob("*/run.json"))
        if stage == "training":
            execute(
                stage,
                [
                    "scripts/train/run_training.py",
                    f"data={KEY}",
                    f"project={root}",
                    "train.epochs=0",
                    "train.workers=0",
                    f"tracking.uri={URI}",
                    "tracking.log_system_metrics=false",
                ],
            )
        else:
            args = [
                "scripts/eval/evaluate.py",
                f"dataset={KEY}",
                "model_id=yolox-s.ac01bdb4.best",
                f"tracking.uri={URI}",
                f"output_root={root}",
                "tracking.description.objective=pretrained-vs-e50-v2",
                "tracking.change_target=finetuning",
                "tracking.change_method=vanilla_finetune",
                "tracking.description.baseline_ref=yolox-s.pretrained",
            ]
            if stage == "reuse":
                args.append(f"run_dir={EVAL}")
            execute(stage, args)
        (path,) = set(root.glob("*/run.json")) - previous
        record = read_json(path)
        tracked = client.get_run(record["mlflow"]["run_id"])
        assert tracked.info.status == "FINISHED" and client.list_artifacts(tracked.info.run_id)
        for role, item in record["dataset_inputs"].items():
            prefix = {"train": "train", "validation": "validation", "evaluation": "eval"}[role]
            assert tracked.data.tags[prefix + "_data.release_key"] == item["release_key"] == KEY
            assert tracked.data.tags[prefix + "_data.input_digest"] == item["input_digest"]
        assert len(tracked.inputs.dataset_inputs) == len(record["dataset_inputs"])
        if stage != "training":
            original = read_json(Path(EVAL) / "metrics.json")
            actual = read_json(path.with_name("metrics.json"))
            assert original == actual, "동일 입력의 평가 지표 불일치"
        write_json(
            OUT / f"{stage}.json",
            {
                "record": str(path),
                "mlflow": tracked.info.run_id,
                "inputs": record["dataset_inputs"],
                "metrics": record.get("metrics_sha256"),
            },
        )
        print(stage, path, tracked.info.run_id)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("training", "reuse", "resume", "replay"):
        raise SystemExit("단계는 training, reuse, resume, replay 중 하나입니다.")
    run(sys.argv[1])
