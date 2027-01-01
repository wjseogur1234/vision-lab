"""가공 데이터의 용도별 경로와 이전 실행의 경로 해석."""

from pathlib import Path
from urllib.parse import unquote, urlsplit

PROCESSED = Path("data/processed")
SCOPES = ("full", "smoke")
FOLDERS = ("raw", "smoke")
SPLITS = ("train", "val", "test")


def profile_for(scope):
    """The historical release key keeps its full profile across folder moves."""
    return "full" if scope == "raw" else scope


def directory_for(profile):
    return "raw" if profile == "full" else profile


def dataset_scope(name: str) -> str:
    """기존 표본 이름에 쓰인 독립 토큰 mini를 구분한다."""
    if not name or name != Path(name).name or name in (".", "..", "metadata", "catalog", "raw", *SCOPES):
        raise ValueError(f"잘못된 데이터셋 이름: {name}")
    return "smoke" if "mini" in name.split("-") else "raw"


def dataset_path(name: str, scope: str | None = None) -> Path:
    default = dataset_scope(name)
    if scope is not None and directory_for(scope) not in FOLDERS:
        raise ValueError(f"잘못된 데이터 용도: {scope}")
    return PROCESSED / directory_for(scope or default) / name


def recorded_path(path: str | Path, repo: Path) -> Path:
    """실험 당시의 경로만 새 위치로 해석하고 저장된 기록은 바꾸지 않는다."""
    if str(path).startswith("file:"):
        uri = urlsplit(str(path))
        path = Path(unquote(uri.path))
        if (
            uri.netloc not in ("", "localhost") or uri.query or uri.fragment
            or not path.is_absolute() or ".." in path.parts
        ):
            raise ValueError("로컬 데이터셋 URI를 확인하세요.")
    path = Path(path)
    for prefix in (repo / PROCESSED, Path("/app") / PROCESSED, PROCESSED):
        if path.is_relative_to(prefix):
            parts = path.relative_to(prefix).parts
            if not parts or ".." in parts:
                return repo / path
            if parts[0] in (*FOLDERS, "full", "catalog"):
                return repo / PROCESSED.joinpath(directory_for(parts[0]), *parts[1:])
            if parts == ("metadata",):
                return repo / PROCESSED / "raw" / "metadata"
            name = parts[1] if parts[0] == "metadata" else parts[0]
            scope = dataset_scope(name.removesuffix(".dvc"))
            return repo / PROCESSED / scope / Path(*parts)
    return repo / path
