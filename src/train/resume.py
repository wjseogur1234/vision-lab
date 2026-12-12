"""학습 재개 전 상태를 검증하고 학습이 끝날 때까지 실행 폴더를 잠근다."""

import logging
import shlex
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import yaml

from tracking import common, provenance, rundir
from tracking.config_diff import differing_keys
from utils.file_io import read_yaml

logger = logging.getLogger(__name__)


LAST_CHECKPOINT = Path("weights/last.pt")


@dataclass(frozen=True)
class ResumeState:
    run_dir: Path
    record: dict
    config: dict
    checkpoint: Path
    sha256: str


def check_overrides(task_overrides: list[str]) -> None:
    if len(task_overrides) != 1 or not task_overrides[0].startswith("resume="):
        raise ValueError("재개할 때는 resume=<실행 폴더>만 지정하세요.")


def check_files(run_dir: Path) -> None:
    for filename in ("run.json", "config.yaml", LAST_CHECKPOINT):
        path = run_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"재개에 필요한 파일이 없습니다: {path}")


def check_location(record: dict, rel_path: str) -> None:
    if record.get("run_dir") != rel_path:
        raise ValueError(
            f"실행 폴더가 저장된 경로와 다릅니다: {record.get('run_dir')} → {rel_path}"
        )


def check_version(record: dict, current: str) -> None:
    previous = (record.get("provenance") or {}).get("libreyolo_version")
    if previous != current:
        raise ValueError(f"LibreYOLO 버전이 다릅니다: 최초 {previous}, 현재 {current}")


def diff_config(initial: dict, current: dict, ignore: set[str]) -> dict[str, tuple]:
    return {
        key: (initial.get(key), current.get(key))
        for key in differing_keys(initial, current, ignore)
    }


def load_config(path: Path) -> dict:
    values = read_yaml(path)
    if not isinstance(values, dict):
        raise TypeError(f"학습 설정은 YAML 매핑이어야 합니다: {path}")
    return values


def warn_on_changed_config(run_dir: Path) -> None:
    """재개 전후의 학습 설정이 다르면 경고한다. 실행 위치를 정하는 키는 뺀다."""
    try:
        initial = load_config(run_dir / "train_config.initial.yaml")
        current = load_config(run_dir / "train_config.yaml")
    except (OSError, TypeError, yaml.YAMLError) as error:
        logger.warning("재개 설정을 비교할 수 없습니다: %s", error)
        return
    changed = diff_config(initial, current, {"project", "name", "exist_ok", "resume"})
    if changed:
        logger.warning("재개 후 달라진 학습 설정: %s", ", ".join(changed))


def _load_state(run_dir: Path, repo_dir: Path) -> ResumeState:
    """잠긴 폴더의 기록과 설정을 확인한다. 재개를 거부하면 파일은 그대로 둔다."""
    check_files(run_dir)
    record = rundir.read_record(run_dir)
    if record.get("schema_version") != 1 or not isinstance(record.get("resumes"), list):
        raise ValueError("지원하는 실행 기록 형식이 아닙니다.")
    check_location(record, rundir.relative_path(run_dir, repo_dir))
    check_version(record, provenance.libreyolo_version())
    config = load_config(run_dir / "config.yaml")
    if record["mlflow_run_id"] is not None:
        common.check_run(config["tracking"]["uri"], record["mlflow_run_id"])
    checkpoint = run_dir / LAST_CHECKPOINT
    digest = provenance.file_sha256(checkpoint)
    if digest is None:
        raise FileNotFoundError(f"재개 체크포인트를 읽을 수 없습니다: {checkpoint}")
    return ResumeState(run_dir, record, config, checkpoint, digest)


@contextmanager
def prepare(folder: str, overrides: list[str], repo_dir: Path) -> Iterator[ResumeState]:
    """검증에 성공한 시점부터 재개한 학습이 끝날 때까지 같은 잠금을 유지한다."""
    with ExitStack() as locks:
        try:
            check_overrides(overrides)
            if not isinstance(folder, str) or not folder.strip():
                raise TypeError("resume에는 실행 폴더 경로를 지정하세요.")
            run_dir = (repo_dir / folder).resolve()
            locks.enter_context(rundir.lock(run_dir))
            state = _load_state(run_dir, repo_dir)
        except Exception as error:
            logger.error(
                "학습 재개 거부: %s\n"
                "처음부터 새 학습: docker compose run --rm lab python scripts/train/run_training.py\n"
                "이전 가중치로 새 학습: docker compose run --rm lab python scripts/train/run_training.py %s",
                error,
                shlex.quote(f"model.weights={Path(str(folder)) / LAST_CHECKPOINT}"),
            )
            raise

        yield state
