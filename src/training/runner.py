import re
from pathlib import Path

from libreyolo import LibreYOLO

VERSION_SUFFIX = re.compile(r"^(?P<base>.+)-v(?P<number>\d+)$")


def free_run_name(project: Path, name: str) -> str:
    match = VERSION_SUFFIX.match(name)
    base, number = (match["base"], int(match["number"])) if match else (name, 1)
    candidate = name
    while (project / candidate).exists():
        number += 1
        candidate = f"{base}-v{number}"
    return candidate


def train(weights: Path, data_yaml: Path, options: dict, loggers: list) -> dict:
    if weights.exists() and not weights.is_file():
        raise ValueError(f"가중치 경로가 파일이 아닙니다: {weights}")
    if "cache" in options:
        raise ValueError("cache 옵션은 지정할 수 없습니다. 항상 false로 고정합니다.")
    weights.parent.mkdir(parents=True, exist_ok=True)
    model = LibreYOLO(str(weights))
    kwargs = dict(options)
    resume = bool(kwargs.get("resume", False))
    return model.train(
        data=str(data_yaml),
        cache=False,
        exist_ok=resume,
        loggers=loggers,
        **kwargs,
    )
