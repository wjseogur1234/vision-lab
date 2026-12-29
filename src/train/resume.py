"""학습 재개 전 상태를 검증하고 학습이 끝날 때까지 실행 폴더를 잠근다."""

import copy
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

from tracking import common, layout, provenance, run_catalog, rundir
from tracking.config_diff import differing_keys
from utils.file_io import read_jsonl, read_yaml

logger = logging.getLogger(__name__)


LAST_CHECKPOINT = Path("weights/last.pt")
BEST_CHECKPOINT = Path("weights/best.pt")
# resume과 함께 바꿀 수 있는 설정이다. epoch는 늘리기만 한다.
EXTENSION_KEYS = ("train.epochs", "train.patience")


def _train_name(key: str) -> str:
    """`train.epochs` 같은 연장 키에서 학습 설정 이름을 꺼낸다."""
    return key.removeprefix("train.")


@dataclass(frozen=True)
class ResumeState:
    run_dir: Path
    record: dict
    # 이번 재개에 쓸 학습 설정이다. 바꾼 값을 반영했고, 파일에는 시도를 기록한 뒤 쓴다.
    config: dict
    checkpoint: Path
    sha256: str
    # {"train.epochs": {"from": 50, "to": 100}}. 바꿀 값이 없으면 비어 있다.
    changes: dict[str, dict] = field(default_factory=dict)


def latest_attempt(record: dict) -> dict:
    """가장 최근 학습 시도다. 재개한 적이 없으면 최초 학습 기록이다."""
    return record["resumes"][-1] if record["resumes"] else record


def _unfinished_changes(record: dict) -> dict[str, dict]:
    """끝나지 않은 마지막 재개가 바꾼 값이다. 다음 재개가 그대로 잇는다."""
    if not record["resumes"]:
        return {}
    last = record["resumes"][-1]
    if (last.get("execution") or {}).get("status") == "completed":
        return {}
    return last.get("config_changes") or {}


def requested_values(record: dict) -> dict[str, object]:
    """지금까지 재개하며 바꾼 학습 설정의 마지막 값이다. 키는 `epochs`처럼 쓴다."""
    values: dict[str, object] = {}
    for attempt in record["resumes"]:
        for key, change in (attempt.get("config_changes") or {}).items():
            values[_train_name(key)] = change["to"]
    return values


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


def plan_changes(
    config: dict, values: dict[str, int], unfinished: dict[str, dict] | None = None
) -> dict[str, dict]:
    """저장된 학습 설정과 비교해 바꿀 값을 정한다. epoch는 늘리기만 한다.

    끝나지 않은 마지막 재개(`unfinished`)의 변경은 그대로 잇는다. 같은 값을 다시 주거나
    값을 주지 않아도 된다.
    """
    train = config.get("train") or {}
    unfinished = unfinished or {}
    changes = {key: change for key, change in unfinished.items() if key not in values}
    for key, value in values.items():
        retried = unfinished.get(key)
        if retried is not None and retried["to"] == value:
            changes[key] = retried
            continue
        name = _train_name(key)
        # 끝나지 않은 변경을 다른 값으로 바꾸면 그 변경 전 값과 비교한다.
        # config.yaml은 이미 그 변경을 반영했을 수도 있다.
        previous = retried["from"] if retried is not None else train.get(name)
        if name == "epochs" and (not isinstance(previous, int) or value <= previous):
            raise ValueError(f"train.epochs는 저장된 값({previous})보다 커야 합니다: {value}")
        if previous != value:
            changes[key] = {"from": previous, "to": value}
    return changes


def _copy_once(source: Path, target: Path) -> None:
    """원본이 덮여도 유지되는 사본을 완성한 뒤 한 번만 공개한다."""
    if target.exists():
        return
    target.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".pt") as temp:
        with source.open("rb") as stream:
            shutil.copyfileobj(stream, temp)
        temp.flush()
        target.hardlink_to(temp.name)


def archive_best(run_dir: Path, epochs: int, repo_dir: Path) -> dict | None:
    """학습을 늘리기 전의 best.pt를 보존한다. 같은 이름의 사본이 있으면 그대로 둔다."""
    best = run_dir / BEST_CHECKPOINT
    if not best.is_file():
        return None
    if (run_dir / ".hydra").is_dir():
        archived = best.with_name(f"best-epoch-{epochs:04d}.pt")
    else:
        archived = run_dir / "weights" / "checkpoint" / f"best_e{epochs}.pt"
    _copy_once(best, archived)
    return {
        "path": rundir.relative_path(archived, repo_dir),
        "sha256": provenance.file_sha256(archived),
    }


def resume_checkpoint(state: ResumeState) -> Path:
    """완료한 학습을 연장할 때만 덮어쓰기 전의 종료본에서 시작한다."""
    epochs = state.changes.get("train.epochs")
    latest = latest_attempt(state.record)
    if not epochs or (latest.get("execution") or {}).get("status") != "completed":
        return state.checkpoint

    # 조기 종료한 학습은 목표 에폭과 실제 마지막 에폭이 다를 수 있다.
    progress = state.run_dir / "progress.json"
    rows = read_jsonl(progress) if progress.is_file() else []
    epoch = int(rows[-1]["epoch"]) if rows else epochs["from"]
    archived = state.checkpoint.with_name(f"last-epoch-{epoch:04d}.pt")
    _copy_once(state.checkpoint, archived)
    if archived.samefile(state.checkpoint) or provenance.file_sha256(archived) != state.sha256:
        raise ValueError(f"기존 종료본과 재개 체크포인트를 확인하세요: {archived}")
    return archived


def apply_to_config(config: dict, changes: dict[str, dict]) -> dict:
    """바꾼 값을 반영한 학습 설정 사본을 돌려준다. 원본은 바꾸지 않는다."""
    updated = copy.deepcopy(config)
    if changes:
        train = updated.setdefault("train", {})
        for key, change in changes.items():
            train[_train_name(key)] = change["to"]
    return updated


def _archived_best(state: ResumeState, epochs: int, repo_dir: Path) -> dict | None:
    """epoch를 늘리기 전 best.pt의 보존 기록이다.

    끝난 학습의 최고점만 구간별로 보존한다. 끝나지 않은 학습의 best.pt는 그 epoch의
    결과가 아니다. 끝나지 않은 연장을 다시 재개하면 그때의 기록을 잇는다.
    """
    latest = latest_attempt(state.record)
    if (latest.get("execution") or {}).get("status") != "completed":
        if "train.epochs" in (latest.get("config_changes") or {}):
            # 같은 연장을 다시 시도한다. 목표 epoch를 바꿔도 보존한 사본은 같다.
            return latest.get("archived_best")
        logger.info("끝나지 않은 학습이라 best.pt를 따로 보존하지 않습니다.")
        return None
    archived = archive_best(state.run_dir, epochs, repo_dir)
    if archived is None:
        logger.warning(
            "끝난 학습의 best.pt가 없어 보존하지 못했습니다: %s", state.run_dir / BEST_CHECKPOINT
        )
    return archived


def extension_record(state: ResumeState, repo_dir: Path) -> dict:
    """재개 시도에 남길 변경 내용이다. epoch를 늘리면 이전 best.pt를 보존한다."""
    if not state.changes:
        return {}
    extension: dict = {"config_changes": state.changes}
    epochs = state.changes.get("train.epochs")
    if epochs is not None:
        extension["archived_best"] = _archived_best(state, epochs["from"], repo_dir)
    return extension


def save_config(run_dir: Path, config: dict) -> None:
    """바꾼 학습 설정을 config.yaml에 쓴다. 중간에 끊겨도 이전 파일이 남는다."""
    text = yaml.safe_dump(config, allow_unicode=True, sort_keys=True)
    fd, temporary = tempfile.mkstemp(dir=run_dir, prefix=".config-", suffix=".yaml")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, layout.configuration(run_dir) / "config.yaml")
    finally:
        Path(temporary).unlink(missing_ok=True)


def check_files(run_dir: Path) -> None:
    for path in (
        layout.metadata(run_dir) / "run.json",
        layout.configuration(run_dir) / "config.yaml",
        run_dir / LAST_CHECKPOINT,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"재개에 필요한 파일이 없습니다: {path}")


def check_location(record: dict, rel_path: str) -> None:
    saved = record.get("run_dir")
    if saved != rel_path and not (
        isinstance(saved, str) and saved.startswith("outputs/runs/")
        and rel_path == "outputs/workspace/" + saved.removeprefix("outputs/runs/")
    ):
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


def warn_on_changed_config(run_dir: Path, expected: dict[str, object] | None = None) -> None:
    """재개 전후의 학습 설정이 다르면 경고한다.

    실행 위치를 정하는 키는 뺀다. 재개하며 바꾼 값(`expected`)은 차이에서 빼고,
    학습 설정에 그 값이 실제로 들어갔는지 따로 확인한다.
    """
    expected = expected or {}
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
    for name, value in expected.items():
        if current.get(name) != value:
            logger.warning(
                "재개할 때 바꾼 %s가 학습에 반영되지 않았습니다: 요청 %s, 실제 %s",
                name,
                value,
                current.get(name),
            )


def _load_state(run_dir: Path, repo_dir: Path, values: dict[str, int]) -> ResumeState:
    """잠긴 폴더의 기록과 설정을 확인한다. 재개를 거부하면 파일은 그대로 둔다."""
    check_files(run_dir)
    record = rundir.read_record(run_dir)
    if record.get("schema_version") not in (1, 2) or not isinstance(record.get("resumes"), list):
        raise ValueError("지원하는 실행 기록 형식이 아닙니다.")
    check_location(record, rundir.relative_path(run_dir, repo_dir))
    check_version(record, provenance.libreyolo_version())
    config = load_config(layout.configuration(run_dir) / "config.yaml")
    changes = plan_changes(config, values, _unfinished_changes(record))
    if record["mlflow_run_id"] is not None:
        common.check_run(config["tracking"]["uri"], record["mlflow_run_id"])
    checkpoint = run_dir / LAST_CHECKPOINT
    digest = provenance.file_sha256(checkpoint)
    if digest is None:
        raise FileNotFoundError(f"재개 체크포인트를 읽을 수 없습니다: {checkpoint}")
    return ResumeState(
        run_dir, record, apply_to_config(config, changes), checkpoint, digest, changes
    )


@contextmanager
def prepare(folder: str, overrides: list[str], repo_dir: Path) -> Iterator[ResumeState]:
    """검증에 성공한 시점부터 재개한 학습이 끝날 때까지 같은 잠금을 유지한다."""
    with ExitStack() as locks:
        try:
            values = check_overrides(overrides)
            if not isinstance(folder, str) or not folder.strip():
                raise TypeError("resume에는 실행 폴더 경로를 지정하세요.")
            run_dir = (repo_dir / run_catalog.resolve(folder)).resolve()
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
