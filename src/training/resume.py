from pathlib import Path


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
