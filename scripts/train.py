import logging
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import hydra
import torch.multiprocessing as mp
import yaml
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from _common import TRAIN_CONFIG_PATH, setup_logging
from training import checks, provenance, rundir, runlog, runner, tracking

logger = logging.getLogger(__name__)


def configure_multiprocessing(method: str) -> None:
    current = mp.get_start_method(allow_none=True)
    if current is None:
        mp.set_start_method(method)
    elif current != method:
        logger.warning("multiprocessing 시작 방식이 이미 %s로 고정돼 있습니다.", current)


def build_train_call(config: dict) -> tuple[Path, Path, dict]:
    weights = Path(config["model"]["weights"])
    data_yaml = Path(config["data_config_dir"]) / f"{config['data']}.yaml"
    options = {**config["train"], "seed": config["seed"]}
    return weights, data_yaml, options


def relative_path(path: Path, repo_dir: Path) -> str:
    return os.path.relpath(path.resolve(), repo_dir.resolve())


def new_execution() -> dict:
    return {
        "started_at": rundir.utc_now(),
        "ended_at": None,
        "status": "running",
        "failed_stage": None,
        "error": None,
    }


def preserve_initial_config(run_dir: Path) -> None:
    applied = run_dir / "train_config.yaml"
    initial = run_dir / "train_config.initial.yaml"
    if not applied.is_file() or initial.exists():
        return
    fd, temporary = tempfile.mkstemp(dir=run_dir, prefix=".train-config-", suffix=".yaml")
    try:
        with os.fdopen(fd, "wb") as destination, applied.open("rb") as source:
            shutil.copyfileobj(source, destination)
        os.replace(temporary, initial)
    finally:
        Path(temporary).unlink(missing_ok=True)


def finish_execution(execution: dict, stage: str, error: BaseException | None = None) -> None:
    if error is None:
        execution["status"] = "completed"
    else:
        execution["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        execution["failed_stage"] = stage
        message = " ".join(str(error).splitlines())
        execution["error"] = f"{type(error).__name__}: {message}".rstrip(": ")
    execution["ended_at"] = rundir.utc_now()


def _run_new_attempt(
    config: dict, overrides: list[str], repo_dir: Path, run_dir: Path, record: dict
) -> dict:
    execution = record["execution"]
    stage = "trainer_init"
    handler = None
    loggers = []
    try:
        rundir.write_record(run_dir, record)
        handler = runlog.attach(run_dir / "execution.log")
        logger.info("실행 시작: %s", record["run_dir"])
        (run_dir / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), "utf-8")
        (run_dir / "overrides.yaml").write_text(
            yaml.safe_dump(overrides, allow_unicode=True), "utf-8"
        )
        weights, data_yaml, options = build_train_call(config)
        stage = "data_check"
        logger.info("데이터 검사: %s", data_yaml)
        dataset_dir = checks.check_dataset(data_yaml, Path(config["raw_dir"]))
        stage = "trainer_init"
        tags = provenance.collect(dataset_dir, repo_dir)
        tags["model"] = str(config["model"]["id"])
        tags["purpose"] = str(config["purpose"])
        weights_info = {
            "path": relative_path(weights, repo_dir),
            "sha256": provenance.file_sha256(weights),
        }
        record["provenance"] = {
            **tags,
            "libreyolo_version": provenance.libreyolo_version(),
            "weights": weights_info,
        }
        rundir.write_record(run_dir, record)

        def save_mlflow_id(run_id: str) -> None:
            record["mlflow_run_id"] = run_id
            rundir.write_record(run_dir, record)

        def mark_training(_start_epoch: int) -> None:
            nonlocal stage
            stage = "training"
            if weights_info["sha256"] is None:
                weights_info["sha256"] = provenance.file_sha256(weights)
                rundir.write_record(run_dir, record)

        tracking_options = config["tracking"]
        loggers = tracking.make_loggers(
            kind=tracking_options["kind"],
            experiment=tracking_options.get("experiment"),
            run_name=record["run_name"],
            tags={**tags, "run_id": record["run_id"], "run_dir": record["run_dir"]},
            options=tracking_options,
            config=config if tracking_options.get("log_config", True) else None,
            on_run_start=save_mlflow_id,
        )
        options.update(project=str(run_dir.parent), name=run_dir.name, resume=False, exist_ok=True)
        logger.info("학습 시작: %s", record["run_name"])
        result = runner.train(weights, data_yaml, options, loggers, on_start=mark_training)
        stage = "finalize"
        preserve_initial_config(run_dir)
        finish_execution(execution, stage)
        rundir.write_record(run_dir, record)
        logger.info("학습 종료: %s", record["run_dir"])
        return result
    except (Exception, KeyboardInterrupt) as error:
        logger.exception("실행 중단 (%s): %s", stage, record["run_dir"])
        finish_execution(execution, stage, error)
        try:
            rundir.write_record(run_dir, record)
        except OSError:
            logger.exception("실행 종료 상태를 저장할 수 없습니다.")
        try:
            preserve_initial_config(run_dir)
        except OSError:
            logger.exception("최초 학습 설정을 보존할 수 없습니다.")
        raise
    finally:
        for backend in loggers:
            backend.close()
        if handler is not None:
            runlog.detach(handler)


def run_new(config: dict, overrides: list[str], repo_dir: Path) -> dict:
    tracking_options = config["tracking"]
    if tracking_options["kind"] == "mlflow":
        try:
            tracking.check_server(tracking_options["uri"])
        except ConnectionError:
            logger.error(
                "MLflow를 시작하세요: docker compose up -d mlflow. "
                "로컬에만 기록하려면 tracking=none으로 새 학습을 시작하세요."
            )
            raise

    default_name = f"{config['model']['id']}_{config['data']}"
    run_dir = rundir.claim(Path(config["project"]), config["name"], default_name=default_name)
    with rundir.lock(run_dir):
        record = {
            "schema_version": 1,
            "run_id": str(uuid.uuid4()),
            "run_name": run_dir.name,
            "task": config["task"],
            "run_dir": relative_path(run_dir, repo_dir),
            "mlflow_run_id": None,
            "sweep_id": None,
            "hydra_job_num": None,
            "execution": new_execution(),
            "provenance": None,
            "resumes": [],
        }
        return _run_new_attempt(config, overrides, repo_dir, run_dir, record)


@hydra.main(version_base=None, config_path=TRAIN_CONFIG_PATH, config_name="train")
def main(cfg):
    config = OmegaConf.to_container(cfg, resolve=True)
    setup_logging(config["log_level"], config["log_levels"])
    configure_multiprocessing(config["workers_start"])
    if config["resume"] is not None:
        raise ValueError("재개는 재개 설정을 연결한 뒤 지원합니다.")

    result = run_new(config, list(HydraConfig.get().overrides.task), Path.cwd())

    logger.info(
        "학습 완료: best_epoch=%s, best_mAP50=%.4f, best_mAP50_95=%.4f",
        result.get("best_epoch"),
        result.get("best_mAP50") or 0.0,
        result.get("best_mAP50_95") or 0.0,
    )
    logger.info("저장 경로: %s", result.get("save_dir"))
    logger.info("최고 가중치: %s", result.get("best_checkpoint"))


if __name__ == "__main__":
    main()
