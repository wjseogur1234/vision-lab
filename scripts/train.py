import logging
import shlex
import uuid
from contextlib import ExitStack
from pathlib import Path

import hydra
import yaml
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from omegaconf import OmegaConf

from _common import (
    TRAIN_CONFIG_PATH,
    configure_multiprocessing,
    interrupt_on_sigterm,
    setup_logging,
)
from training import checks, provenance, resume, rundir, runlog, runner, tracking

logger = logging.getLogger(__name__)


def _run_attempt(
    config: dict,
    repo_dir: Path,
    run_dir: Path,
    record: dict,
    attempt: dict,
    *,
    overrides: list[str] | None = None,
) -> dict:
    execution = attempt["execution"]
    checkpoint = attempt.get("checkpoint")
    stage = "setup"
    handler = None
    loggers = []
    try:
        rundir.write_record(run_dir, record)
        handler = runlog.attach(run_dir / "execution.log")
        if checkpoint is None:
            logger.info("실행 시작: %s", record["run_dir"])
            (run_dir / "config.yaml").write_text(
                yaml.safe_dump(config, allow_unicode=True), "utf-8"
            )
            (run_dir / "overrides.yaml").write_text(
                yaml.safe_dump(overrides, allow_unicode=True), "utf-8"
            )
        else:
            logger.info("재개 %d 시작: %s", attempt["number"], record["run_dir"])
        weights, data_yaml, options = runner.build_train_call(config)
        if checkpoint is not None:
            weights = run_dir / "weights" / "last.pt"
        stage = "data_check"
        logger.info("데이터 검사: %s", data_yaml)
        dataset_dir = checks.check_dataset(data_yaml, Path(config["raw_dir"]))
        stage = "trainer_init"
        tags = provenance.collect(dataset_dir, repo_dir)
        tags["model"] = str(config["model"]["id"])
        tags["purpose"] = str(config["purpose"])
        weights_info = (
            checkpoint
            if checkpoint is not None
            else {
                "path": rundir.relative_path(weights, repo_dir),
                "sha256": provenance.file_sha256(weights),
            }
        )
        attempt["provenance"] = {
            **tags,
            "libreyolo_version": provenance.libreyolo_version(),
            "weights": weights_info,
        }
        if checkpoint is None and (source_id := provenance.source_run_id(weights)):
            record["source_run_id"] = source_id
        rundir.write_record(run_dir, record)

        def save_mlflow_id(run_id: str) -> None:
            record["mlflow_run_id"] = run_id
            rundir.write_record(run_dir, record)

        def mark_training(start_epoch: int) -> None:
            nonlocal stage
            stage = "training"
            if checkpoint is not None:
                attempt["start_epoch"] = start_epoch
                rundir.write_record(run_dir, record)
            elif weights_info["sha256"] is None:
                weights_info["sha256"] = provenance.file_sha256(weights)
                rundir.write_record(run_dir, record)

        tracking_options = config["tracking"]
        tracking_kind = tracking_options["kind"]
        mlflow_run_id = None
        if checkpoint is not None:
            mlflow_run_id = record["mlflow_run_id"]
            tracking_kind = "mlflow" if mlflow_run_id else "none"

        loggers = tracking.make_loggers(
            kind=tracking_kind,
            experiment=tracking_options.get("experiment"),
            run_name=record["run_name"],
            tags={**tags, "run_id": record["run_id"], "run_dir": record["run_dir"]},
            options=tracking_options,
            config=config if tracking_options.get("log_config", True) else None,
            on_run_start=save_mlflow_id,
            resume_run_id=mlflow_run_id,
        )
        options.update(
            project=str(run_dir.parent),
            name=run_dir.name,
            resume=str(weights) if checkpoint is not None else False,
            exist_ok=True,
        )
        logger.info("학습 시작: %s", record["run_name"])
        model_options = config["model"]
        result = runner.train(
            weights,
            data_yaml,
            options,
            loggers,
            on_start=mark_training,
            # 재개는 체크포인트에서 모델을 읽는다. 옮겨 받기는 새 학습에만 쓴다.
            model_class=model_options.get("model_class") if checkpoint is None else None,
            size=model_options.get("size"),
        )
        stage = "finalize"
        if checkpoint is None:
            rundir.preserve_initial_config(run_dir)
        else:
            resume.warn_on_changed_config(run_dir)
        rundir.finish_execution(execution, stage)
        rundir.write_record(run_dir, record)
        logger.info("학습 종료: %s", record["run_dir"])
        return result
    except (Exception, KeyboardInterrupt) as error:
        logger.exception("실행 중단 (%s): %s", stage, record["run_dir"])
        rundir.finish_execution(execution, stage, error)
        try:
            rundir.write_record(run_dir, record)
        except OSError:
            logger.exception("실행 종료 상태를 저장할 수 없습니다.")
        if checkpoint is None:
            try:
                rundir.preserve_initial_config(run_dir)
            except OSError:
                logger.exception("최초 학습 설정을 보존할 수 없습니다.")
        raise
    finally:
        for backend in loggers:
            backend.close()
        if handler is not None:
            runlog.detach(handler)


def run_new(
    config: dict,
    overrides: list[str],
    repo_dir: Path,
    *,
    sweep_id: str | None = None,
    hydra_job_num: int | None = None,
) -> dict:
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

    run_dir = rundir.claim(Path(config["project"]), config["name"])
    with rundir.lock(run_dir):
        record = {
            "schema_version": 1,
            "run_id": str(uuid.uuid4()),
            "run_name": run_dir.name,
            "task": config["task"],
            "run_dir": rundir.relative_path(run_dir, repo_dir),
            "mlflow_run_id": None,
            "sweep_id": sweep_id,
            "hydra_job_num": hydra_job_num,
            "execution": rundir.new_execution(),
            "provenance": None,
            "resumes": [],
        }
        return _run_attempt(config, repo_dir, run_dir, record, record, overrides=overrides)


def run_resume(folder: str, overrides: list[str], repo_dir: Path) -> dict:
    with ExitStack() as locks:
        try:
            resume.check_overrides(overrides)
            if not isinstance(folder, str) or not folder.strip():
                raise TypeError("resume에는 실행 폴더 경로를 지정하세요.")
            run_dir = (repo_dir / folder).resolve()
            locks.enter_context(rundir.lock(run_dir))
            resume.check_files(run_dir)
            record = rundir.read_record(run_dir)
            if record.get("schema_version") != 1 or not isinstance(record.get("resumes"), list):
                raise ValueError("지원하는 실행 기록 형식이 아닙니다.")
            resume.check_location(record, rundir.relative_path(run_dir, repo_dir))
            resume.check_version(record, provenance.libreyolo_version())
            config = resume.load_config(run_dir / "config.yaml")
            if record["mlflow_run_id"] is not None:
                tracking.check_run(config["tracking"]["uri"], record["mlflow_run_id"])
            checkpoint = run_dir / "weights" / "last.pt"
            checkpoint_hash = provenance.file_sha256(checkpoint)
            if checkpoint_hash is None:
                raise FileNotFoundError(f"재개 체크포인트를 읽을 수 없습니다: {checkpoint}")
        except Exception as error:
            logger.error(
                "학습 재개 거부: %s\n"
                "처음부터 새 학습: docker compose run --rm lab python scripts/train.py\n"
                "이전 가중치로 새 학습: docker compose run --rm lab python scripts/train.py %s",
                error,
                shlex.quote(f"model.weights={Path(str(folder)) / 'weights' / 'last.pt'}"),
            )
            raise

        rundir.preserve_initial_config(run_dir)
        attempt = {
            "number": len(record["resumes"]) + 1,
            "checkpoint": {
                "path": rundir.relative_path(checkpoint, repo_dir),
                "sha256": checkpoint_hash,
            },
            "start_epoch": None,
            "execution": rundir.new_execution(),
            "provenance": None,
        }
        record["resumes"].append(attempt)
        return _run_attempt(config, repo_dir, run_dir, record, attempt)


@hydra.main(version_base=None, config_path=TRAIN_CONFIG_PATH, config_name="train")
def main(cfg):
    config = OmegaConf.to_container(cfg, resolve=True)
    setup_logging(config["log_level"], config["log_levels"])
    interrupt_on_sigterm()
    configure_multiprocessing(config["workers_start"])
    hydra_config = HydraConfig.get()
    overrides = list(hydra_config.overrides.task)
    if config["resume"] is None:
        sweep_id = None
        job_num = None
        if hydra_config.mode == RunMode.MULTIRUN:
            sweep_id = Path(hydra_config.sweep.dir).name
            job_num = hydra_config.job.num
        result = run_new(config, overrides, Path.cwd(), sweep_id=sweep_id, hydra_job_num=job_num)
    else:
        result = run_resume(config["resume"], overrides, Path.cwd())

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
