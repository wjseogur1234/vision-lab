"""학습 실행 한 번의 흐름. 신규 학습과 재개를 맡는다.

실행 폴더 확보, 실행 기록, 데이터 검사, 출처 수집, MLflow 연결, LibreYOLO 호출을 묶는다.
run_training은 설정의 resume 값으로 신규 학습과 재개를 구분한다.
"""

import logging
import math
from collections.abc import Callable
from pathlib import Path

from tracking import common, layout, mlflow_views, provenance, rundir, session
from tracking import train as train_tracking
from tracking.progress import sync_progress
from tracking.run_archive import checkout
from train import checks, resume, runner
from utils.file_io import write_yaml

logger = logging.getLogger(__name__)


def _attempt_provenance(
    config: dict, repo_dir: Path, dataset_dir: Path, weights: Path, checkpoint: dict | None
) -> tuple[dict[str, str], dict]:
    """데이터·코드 출처 태그와 시작 가중치의 경로·해시를 모은다."""
    tags = provenance.collect(dataset_dir, repo_dir)
    tags["model"] = str(config["model"]["id"])
    tags["purpose"] = str(config["purpose"])
    if checkpoint is not None:
        return tags, checkpoint
    weights_info = {
        "path": rundir.relative_path(weights, repo_dir),
        "sha256": provenance.file_sha256(weights),
    }
    return tags, weights_info


def _baseline_path(
    config: dict, repo_dir: Path, record: dict, checkpoint: dict | None
) -> Path | None:
    """새 학습에서 빈 모델에 가중치를 옮겨 받을 때만 기준 가중치 경로를 정한다."""
    model_options = config["model"]
    if checkpoint is not None or not model_options.get("model_class"):
        return None
    return repo_dir / record["run_dir"] / "weights" / "initial.pt"


def _baseline_weights(
    repo_dir: Path, weights: Path, weights_info: dict, baseline_path: Path | None
) -> dict:
    """첫 에폭 직전의 기준 가중치 기록이다.

    시작 가중치를 학습 중에 내려받았으면 이때 해시를 채운다.
    옮겨 받은 가중치를 저장했으면 그 파일을 가리킨다.
    """
    if weights_info["sha256"] is None:
        weights_info["sha256"] = provenance.file_sha256(weights)
    if baseline_path is None:
        return weights_info
    return {
        "path": rundir.relative_path(baseline_path, repo_dir),
        "sha256": provenance.file_sha256(baseline_path),
    }


def _run_attempt(
    config: dict,
    repo_dir: Path,
    run_dir: Path,
    record: dict,
    attempt: dict,
    *,
    overrides: list[str] | None = None,
    resume_log_checkpoints: bool = False,
    save_curves: Callable[[Path], None] | None = None,
) -> dict:
    checkpoint = attempt.get("checkpoint")
    with (
        mlflow_views.on_finish(run_dir, config["tracking"]),
        session.training_attempt(run_dir, record, attempt) as progress,
    ):
        if checkpoint is None:
            logger.info("실행 시작: %s", record["run_dir"])
            write_yaml(layout.configuration(run_dir) / "config.yaml", config, sort_keys=True)
            write_yaml(layout.configuration(run_dir) / "overrides.yaml", overrides, sort_keys=True)
        else:
            logger.info("재개 %d 시작: %s", attempt["number"], record["run_dir"])
            if attempt.get("config_changes"):
                # 시도를 기록한 뒤에 쓴다. 실패해도 다음 재개가 이 변경을 잇는다.
                resume.save_config(run_dir, config)
        weights, data_yaml, options = runner.build_train_call(
            config, checkpoint=repo_dir / checkpoint["path"] if checkpoint is not None else None
        )
        progress.stage = "data_check"
        logger.info("데이터 검사: %s", data_yaml)
        dataset_dir = checks.check_dataset(data_yaml, Path(config["raw_dir"]))
        progress.stage = "trainer_init"
        tags, weights_info = _attempt_provenance(
            config, repo_dir, dataset_dir, weights, checkpoint
        )
        attempt["provenance"] = {
            **tags,
            "libreyolo_version": provenance.libreyolo_version(),
            "weights": weights_info,
        }
        if config.get("dataset_inputs"):
            attempt["dataset_inputs"] = config["dataset_inputs"]
        if checkpoint is None and (source_id := provenance.source_run_id(weights)):
            record["source_run_id"] = source_id
        rundir.write_record(run_dir, record)
        if record.get("schema_version") == 2:
            if checkpoint is None:
                record["dataset"] = provenance.dataset_info(dataset_dir, repo_dir, tags)
            record["training"] = config["train"]
        if record.get("experiment_name"):
            attempt["provenance"]["torch_version"] = provenance.torch_version()
            session.write_metadata(run_dir, record)

        model_options = config["model"]
        baseline_path = _baseline_path(config, repo_dir, record, checkpoint)

        def mark_training(start_epoch: int) -> None:
            progress.stage = "training"
            if checkpoint is not None:
                attempt["start_epoch"] = start_epoch
            else:
                record["provenance"]["baseline_weights"] = _baseline_weights(
                    repo_dir, weights, weights_info, baseline_path
                )
            rundir.write_record(run_dir, record)

        changes = attempt.get("config_changes") or {}
        logging_config = config
        if checkpoint is not None:
            # 이번 호출의 업로드 선택을 학습 설정 스냅샷에 덮어쓰지 않는다.
            tracking = {**config["tracking"], "log_checkpoints": resume_log_checkpoints}
            logging_config = {**config, "tracking": tracking}
        loggers = train_tracking.make_run_loggers(
            logging_config,
            repo_dir=repo_dir,
            run_dir=run_dir,
            dataset_dir=dataset_dir,
            record=record,
            tags=tags,
            resuming=checkpoint is not None,
            # MLflow param은 바꿀 수 없다. 재개할 때 바꾼 값은 tag로 남긴다.
            resume_tags={
                f"resume.{attempt['number']}.{key}": f"{change['from']}→{change['to']}"
                for key, change in changes.items()
            },
        )
        progress.attach_loggers(loggers)
        options.update(
            project=str(run_dir.parent),
            name=run_dir.name,
            resume=str(weights) if checkpoint is not None else False,
            exist_ok=True,
        )
        logger.info("학습 시작: %s", record["run_name"])
        result = runner.train(
            weights,
            data_yaml,
            options,
            loggers,
            on_start=mark_training,
            # 재개는 체크포인트에서 모델을 읽는다. 옮겨 받기는 새 학습에만 쓴다.
            model_class=model_options.get("model_class") if checkpoint is None else None,
            size=model_options.get("size"),
            baseline_path=baseline_path,
        )
        progress.stage = "finalize"
        sync_progress(run_dir)
        if save_curves is not None:
            save_curves(run_dir)
        if checkpoint is None:
            rundir.preserve_initial_config(run_dir)
        else:
            resume.warn_on_changed_config(run_dir, resume.requested_values(record))
        return result


def run_training(
    config: dict,
    overrides: list[str],
    repo_dir: Path,
    *,
    sweep_id: str | None = None,
    hydra_job_num: int | None = None,
    save_curves: Callable[[Path], None] | None = None,
    bind_inputs: Callable | None = None,
) -> dict:
    """재개할 때는 기존 실행 폴더에서 학습 설정을 읽는다."""
    if config.get("resume") is not None:
        # 재개 시 과거 설정의 true를 되살리지 않는다. 업로드는 이번 호출에서 선택한다.
        resume_args = [arg for arg in overrides if not arg.startswith("tracking.log_checkpoints=")]
        return run_resume(
            config["resume"], resume_args, repo_dir, save_curves=save_curves,
            log_checkpoints=config.get("tracking", {}).get("log_checkpoints") is True,
            bind_inputs=bind_inputs,
        )
    return run_new(
        bind_inputs(config, repo_dir) if bind_inputs else config, overrides, repo_dir,
        sweep_id=sweep_id, hydra_job_num=hydra_job_num, save_curves=save_curves,
    )


def run_new(
    config: dict,
    overrides: list[str],
    repo_dir: Path,
    *,
    sweep_id: str | None = None,
    hydra_job_num: int | None = None,
    save_curves: Callable[[Path], None] | None = None,
) -> dict:
    # 기존 실험명 생성기가 확인하던 학습률은 실행 폴더를 만들기 전에 검사한다.
    lr0 = config["train"].get("lr0")
    if lr0 is not None and not 0 < float(lr0) < math.inf:
        raise ValueError("학습률은 양수여야 합니다.")
    tracking_options = config["tracking"]
    purpose = str(config.get("purpose") or "manual")
    if purpose == "smoke" and tracking_options["kind"] == "mlflow":
        raise ValueError("smoke 실행은 로컬 전용입니다(ADR-0009 1B). tracking=none으로 실행하세요.")
    if tracking_options["kind"] == "mlflow":
        try:
            common.check_server(tracking_options["uri"])
        except ConnectionError:
            logger.error(
                "MLflow를 시작하세요: docker compose up -d mlflow. "
                "로컬에만 기록하려면 tracking=none으로 새 학습을 시작하세요."
            )
            raise

    kind = "smoke" if purpose == "smoke" else "train"
    experiment = layout.experiment_name(config, kind, dataset=config["data"])
    variant = layout.model_variant(config, config["model"]["id"])
    run_dir, fields = layout.allocate(
        Path(config["project"]), experiment, kind, seed=config.get("seed")
    )
    layout.training_paths(run_dir)
    if tracking_options["kind"] == "mlflow":
        config = {**config, "tracking": {**tracking_options, "experiment": experiment}}
    with rundir.lock(run_dir):
        record = session.new_training_record(
            run_dir,
            repo_dir,
            task=config["task"],
            sweep_id=sweep_id,
            hydra_job_num=hydra_job_num,
        )
        record.update(fields)
        record["execution"]["started_at"] = fields["created_at"]
        record["splits"] = ["train", "val"]
        record["model"] = config["model"]["id"]
        record["variant"] = variant
        record["training"] = config["train"]
        return _run_attempt(
            config, repo_dir, run_dir, record, record, overrides=overrides, save_curves=save_curves
        )


def run_resume(
    folder: str,
    overrides: list[str],
    repo_dir: Path,
    *,
    save_curves: Callable[[Path], None] | None = None,
    log_checkpoints: bool = False,
    bind_inputs: Callable | None = None,
) -> dict:
    """중단된 학습을 잇는다.

    train.epochs를 주면 그 epoch까지 늘리고, train.patience를 주면 조기 종료 기준을 바꾼다.
    """
    with resume.prepare(folder, overrides, repo_dir) as state:
        # 검증은 보존본을 만들거나 세션에 재개 시도를 추가하기 전에 끝낸다.
        config = bind_inputs(state.config, repo_dir, state.record) if bind_inputs else state.config
        checkout(state.run_dir)
        rundir.preserve_initial_config(state.run_dir)
        attempt = session.add_resume(
            state.record,
            checkpoint=rundir.relative_path(resume.resume_checkpoint(state), repo_dir),
            sha256=state.sha256,
            extension=resume.extension_record(state, repo_dir),
        )
        return _run_attempt(
            config, repo_dir, state.run_dir, state.record, attempt,
            resume_log_checkpoints=log_checkpoints, save_curves=save_curves,
        )
