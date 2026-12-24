"""릴리스 필드로만 이름을 만든다. 기존 폴더명은 파싱하지 않는다."""

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

from utils.dataset_paths import SCOPES, dataset_path

TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
VARIANTS = {
    "original",
    "reviewed",
    "filtered",
    "dedup",
    "balanced",
    "synthetic",
    "augmented",
    "merged",
    "mini",
}


@dataclass(frozen=True)
class Identity:
    profile: str
    source: str
    target: str
    release: int
    scale: str = ""
    resolution: str = ""
    variant: str = ""
    split_tag: str = ""

    def __post_init__(self):
        if self.profile not in SCOPES or type(self.release) is not int or self.release < 1:
            raise ValueError("프로필과 릴리스 번호를 확인하세요.")
        for value in (self.source, self.target):
            if not isinstance(value, str) or not TOKEN.fullmatch(value):
                raise ValueError(f"잘못된 식별 필드: {value}")
            if {"latest", "final"} & set(value.split("-")):
                raise ValueError("latest와 final은 식별자에 쓸 수 없습니다.")
        for field, pattern in (
            ("scale", r"[1-9][0-9]*[km]?"),
            ("resolution", r"long[1-9][0-9]*|[1-9][0-9]*x[1-9][0-9]*"),
            ("split_tag", r"s[23](?:-(?:random|video|location|camera|time))?"),
        ):
            value = getattr(self, field)
            if not isinstance(value, str) or value and not re.fullmatch(pattern, value):
                raise ValueError(f"잘못된 {field}: {value}")
        if not isinstance(self.variant, str) or self.variant and self.variant not in VARIANTS:
            raise ValueError(f"지원하지 않는 구성: {self.variant}")

    @property
    def dataset_id(self) -> str:
        return f"{self.source}-{self.target}"

    @property
    def configuration(self) -> str:
        parts = (self.scale, self.resolution, self.variant, self.split_tag)
        return "-".join(filter(None, parts)) or "default"

    @property
    def canonical_name(self) -> str:
        suffix = "" if self.configuration == "default" else "-" + self.configuration
        return f"{self.dataset_id}{suffix}-v{self.release}"

    @property
    def release_key(self) -> str:
        return f"{self.profile}/{self.dataset_id}/{self.configuration}/v{self.release}"

    def fields(self) -> dict:
        return {
            "identity": asdict(self),
            "dataset_id": self.dataset_id,
            "configuration": self.configuration,
            "canonical_name": self.canonical_name,
            "release_key": self.release_key,
            "profile": self.profile,
        }

    def destinations(self, repo: Path) -> tuple[Path, Path]:
        root = repo / dataset_path(self.canonical_name, self.profile).parent
        return self.check_paths(root, repo / "configs/data")

    def check_paths(self, output: Path, configs: Path) -> tuple[Path, Path]:
        folder = output / self.canonical_name
        config = configs / f"{self.canonical_name}.yaml"
        for path in (folder, config, folder.with_suffix(".dvc"), config.with_suffix(".yaml.dvc")):
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"릴리스 경로 충돌: {path}")
        return folder, config


def build_id() -> str:
    return f"build-{uuid4().hex}"
