import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


def check_overrides(task_overrides: list[str]) -> None:
    if len(task_overrides) != 1 or not task_overrides[0].startswith("resume="):
        raise ValueError("재개할 때는 resume=<실행 폴더>만 지정하세요.")


def check_files(run_dir: Path) -> None:
    for filename in ("run.json", "config.yaml", "weights/last.pt"):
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
    keys = (initial.keys() | current.keys()) - ignore
    return {
        key: (initial.get(key), current.get(key))
        for key in sorted(keys)
        if key not in initial or key not in current or initial[key] != current[key]
    }


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream)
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
