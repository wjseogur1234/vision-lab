"""학습 재개 전 상태를 검증하고 학습이 끝날 때까지 실행 폴더를 잠근다."""

import logging
import os
import shlex
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from tracking import common, provenance, rundir
from tracking.config_diff import differing_keys
from utils.file_io import read_yaml, write_yaml

logger = logging.getLogger(__name__)


LAST_CHECKPOINT = Path("weights/last.pt")
BEST_CHECKPOINT = Path("weights/best.pt")
# 끝난 학습을 더 이어 갈 때만 resume과 함께 받는 설정이다.
EXTENSION_KEYS = ("train.epochs", "train.patience")


@dataclass(frozen=True)
class ResumeState:
    run_dir: Path
    record: dict
    config: dict
    checkpoint: Path
    sha256: str
    # {"train.epochs": {"from": 50, "to": 100}}. 바꿀 값이 없으면 비어 있다.
    changes: dict = field(default_factory=dict)


def _non_negative_int(key: str, value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise ValueError(f"{key}는 정수여야 합니다: {value}") from None
    if number < 0:
        raise ValueError(f"{key}는 0 이상이어야 합니다: {value}")
    return number


def check_overrides(task_overrides: list[str]) -> dict[str, int]:
    """resume=<실행 폴더>와 학습 연장 값만 받는다. 연장 값을 돌려준다."""
    folders = 0
    values: dict[str, int] = {}
    for item in task_overrides:
        key, _, value = item.partition("=")
        if key == "resume":
            folders += 1
        elif key in EXTENSION_KEYS and key not in values:
            values[key] = _non_negative_int(key, value)
        else:
            raise ValueError(
                "재개할 때는 resume=<실행 폴더>만 지정하세요. "
                f"학습을 늘릴 때만 {', '.join(EXTENSION_KEYS)}를 함께 받습니다."
            )
    if folders != 1:
        raise ValueError("재개할 때는 resume=<실행 폴더>를 한 번 지정하세요.")
    return values


def plan_changes(config: dict, values: dict[str, int]) -> dict[str, dict]:
    """저장된 학습 설정과 비교해 바꿀 값을 정한다. epoch는 늘리기만 한다."""
    train = config.get("train") or {}
    changes = {}
    for key, value in values.items():
        name = key.split(".", 1)[1]
        previous = train.get(name)
        if name == "epochs" and (not isinstance(previous, int) or value <= previous):
            raise ValueError(f"train.epochs는 저장된 값({previous})보다 커야 합니다: {value}")
        if previous != value:
            changes[key] = {"from": previous, "to": value}
    return changes


def archive_best(run_dir: Path, epochs: int, repo_dir: Path) -> dict | None:
    """학습을 늘리기 전의 best.pt를 보존한다. 같은 이름의 사본이 있으면 그대로 둔다."""
    best = run_dir / BEST_CHECKPOINT
    if not best.is_file():
        return None
    archived = run_dir / "weights" / "checkpoint" / f"best_e{epochs}.pt"
    if not archived.exists():
        archived.parent.mkdir(exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=archived.parent, prefix=".best-", suffix=".pt")
        try:
            with os.fdopen(fd, "wb") as destination, best.open("rb") as source:
                shutil.copyfileobj(source, destination)
            os.replace(temporary, archived)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return {
        "path": rundir.relative_path(archived, repo_dir),
        "sha256": provenance.file_sha256(archived),
    }


def apply_changes(state: ResumeState, repo_dir: Path) -> dict:
    """확인한 연장 값을 저장된 설정에 쓴다. 기록에 남길 내용을 돌려준다."""
    if not state.changes:
        return {}
    extension: dict = {"config_changes": state.changes}
    epochs = state.changes.get("train.epochs")
    if epochs is not None:
        extension["archived_best"] = archive_best(state.run_dir, epochs["from"], repo_dir)
    for key, change in state.changes.items():
        state.config["train"][key.split(".", 1)[1]] = change["to"]
    write_yaml(state.run_dir / "config.yaml", state.config, sort_keys=True)
    return extension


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


def warn_on_changed_config(run_dir: Path, expected: frozenset[str] = frozenset()) -> None:
    """재개 전후의 학습 설정이 다르면 경고한다.

    실행 위치를 정하는 키와 재개할 때 지정한 연장 값(`expected`)은 뺀다.
    """
    try:
        initial = load_config(run_dir / "train_config.initial.yaml")
        current = load_config(run_dir / "train_config.yaml")
    except (OSError, TypeError, yaml.YAMLError) as error:
        logger.warning("재개 설정을 비교할 수 없습니다: %s", error)
        return
    ignore = {"project", "name", "exist_ok", "resume", *expected}
    changed = diff_config(initial, current, ignore)
    if changed:
        logger.warning("재개 후 달라진 학습 설정: %s", ", ".join(changed))


def _load_state(run_dir: Path, repo_dir: Path, values: dict[str, int]) -> ResumeState:
    """잠긴 폴더의 기록과 설정을 확인한다. 재개를 거부하면 파일은 그대로 둔다."""
    check_files(run_dir)
    record = rundir.read_record(run_dir)
    if record.get("schema_version") != 1 or not isinstance(record.get("resumes"), list):
        raise ValueError("지원하는 실행 기록 형식이 아닙니다.")
    check_location(record, rundir.relative_path(run_dir, repo_dir))
    check_version(record, provenance.libreyolo_version())
    config = load_config(run_dir / "config.yaml")
    changes = plan_changes(config, values)
    if record["mlflow_run_id"] is not None:
        common.check_run(config["tracking"]["uri"], record["mlflow_run_id"])
    checkpoint = run_dir / LAST_CHECKPOINT
    digest = provenance.file_sha256(checkpoint)
    if digest is None:
        raise FileNotFoundError(f"재개 체크포인트를 읽을 수 없습니다: {checkpoint}")
    return ResumeState(run_dir, record, config, checkpoint, digest, changes)


@contextmanager
def prepare(folder: str, overrides: list[str], repo_dir: Path) -> Iterator[ResumeState]:
    """검증에 성공한 시점부터 재개한 학습이 끝날 때까지 같은 잠금을 유지한다."""
    with ExitStack() as locks:
        try:
            values = check_overrides(overrides)
            if not isinstance(folder, str) or not folder.strip():
                raise TypeError("resume에는 실행 폴더 경로를 지정하세요.")
            run_dir = (repo_dir / folder).resolve()
            locks.enter_context(rundir.lock(run_dir))
            state = _load_state(run_dir, repo_dir, values)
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
