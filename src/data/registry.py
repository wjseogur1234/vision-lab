"""원본 실행 이력을 유지하는 로컬 릴리스 목록과 별칭 조회."""

import re
from dataclasses import dataclass
from pathlib import Path

from data.fingerprint import fingerprint, frame_fingerprint
from data.identity import Identity
from utils.dataset_paths import SCOPES, dataset_path, profile_for, recorded_path
from utils.file_io import read_yaml, sha256_file

REGISTRY = Path("data/registry/datasets.yaml")
RUN_INPUTS = REGISTRY.with_name("run-inputs.csv")
SHA256 = re.compile("[0-9a-f]{64}")


@dataclass(frozen=True)
class Selection:
    folder: Path
    row: dict | None = None

    @property
    def name(self) -> str:
        return self.folder.name

    def verify(self, *, root=None, class_map=None, checked=None) -> dict:
        """해시가 필요한 작업 직전에 실제 입력을 검증한다."""
        if self.row is None:
            raise ValueError("등록되지 않은 데이터셋")
        row = self.row
        if row["identity"]["target"] == "frames":
            report = frame_fingerprint(
                self.folder,
                self.folder.parents[3] / row["frame_manifest"],
                row["frame_prefix"],
            )
        else:
            report = fingerprint(
                self.folder,
                root=root,
                group_by=row.get("group_by"),
                class_map=class_map,
                checked=checked,
            )
        if (
            report["fingerprints"]["dataset"] != row["dataset_digest"]
            or ("fingerprints" in row and report["fingerprints"] != row["fingerprints"])
            or report["manifest_sha256"] != row["manifest_sha256"]
            or {s: v["dataset"] for s, v in report["parts"].items()} != row["split_digests"]
        ):
            raise ValueError(f"릴리스 콘텐츠 불일치: {row['uid']}")
        if (
            row.get("split_plan")
            and sha256_file(self.folder.parents[3] / row["split_plan"]) != row["split_plan_sha256"]
        ):
            raise ValueError("분할안 원본 불일치")
        return report


class Registry:
    def __init__(self, rows: list[dict], repo: Path):
        self.repo = repo
        self.rows = rows
        paths, uids, keys, names = set(), set(), set(), set()
        for row in rows:
            uid, profile, status = row["uid"], row["profile"], row["status"]
            if not re.fullmatch(r"ds-[a-z0-9]+", uid) or uid in uids or profile not in SCOPES:
                raise ValueError(f"UID 중복 또는 잘못된 프로필: {uid}")
            uids.add(uid)
            if status not in {"verified", "unverified", "conflict"}:
                raise ValueError(f"알 수 없는 상태: {status}")
            if not isinstance(row.get("aliases"), list):
                raise TypeError("별칭 목록이 필요합니다.")
            for name in row["aliases"]:
                dataset_path(name, profile)
            if status != "verified":
                continue
            identity = Identity(**row["identity"])
            for key, value in identity.fields().items():
                if key != "identity" and row.get(key) != value:
                    raise ValueError(f"릴리스 필드 불일치: {key}")
            path = Path(row["path"])
            if path != dataset_path(path.name, profile) or path.name not in (
                *row["aliases"],
                identity.canonical_name,
            ):
                raise ValueError(f"등록 경로 불일치: {path}")
            name = (profile, identity.canonical_name)
            if path in paths or identity.release_key in keys or name in names:
                raise ValueError(f"릴리스 키 또는 경로 충돌: {path}")
            paths.add(path)
            keys.add(identity.release_key)
            names.add(name)
            # 통합된 옛 폴더는 별도 실경로로 선택하지 않는다.
            for alias, history in row.get("alias_history", {}).items():
                old = dataset_path(alias, profile)
                saved = history.get("fiftyone")
                if (
                    alias not in row["aliases"]
                    or alias in row.get("replicas", {})
                    or old in paths
                    or history["path"] != str(old)
                    or history["dataset_digest"] != row["dataset_digest"]
                    or history["manifest_sha256"] != row["manifest_sha256"]
                    or not SHA256.fullmatch(history["metadata_sha256"])
                    or (saved and (
                        saved.get("previous_name", saved["name"]) != alias
                        or saved["name"] == (row.get("fiftyone") or {}).get("name")
                    ))
                ):
                    raise ValueError("통합한 이전 이름의 출처 불일치")
                paths.add(old)
            for alias, replica in row.get("replicas", {}).items():
                duplicate = dataset_path(alias, profile)
                allowed = {
                    "path",
                    "dataset_digest",
                    "manifest_sha256",
                    "metadata_sha256",
                    "dvc_pointer",
                    "pointer_sha256",
                    "pointer_commit",
                    "pointer_md5",
                    "dataset_hash",
                    "hash_source",
                    "fiftyone",
                    "snapshot_ref",
                }
                if (
                    set(replica) - allowed
                    or alias not in row["aliases"]
                    or duplicate in paths
                    or replica["path"] != str(duplicate)
                    or replica["dataset_digest"] != row["dataset_digest"]
                    or replica["manifest_sha256"] != row["manifest_sha256"]
                ):
                    raise ValueError("동일 콘텐츠 사본의 검증 근거가 다릅니다.")
                paths.add(duplicate)
            if row.get("split_plan"):
                plan = Path(row["split_plan"])
                if (
                    plan.is_absolute()
                    or ".." in plan.parts
                    or not SHA256.fullmatch(row.get("split_plan_sha256") or "")
                ):
                    raise ValueError("분할안 경로 또는 해시 오류")
            splits = row["split_digests"]
            frames = identity.target == "frames"
            if frames and (
                splits
                or identity.split_tag
                or row.get("frame_prefix") not in row["aliases"]
                or not row.get("frame_manifest")
                or not Path(row["frame_manifest"]).is_relative_to("data/processed/raw")
                or ".." in Path(row["frame_manifest"]).parts
            ):
                raise ValueError("프레임의 원본 참조 오류")
            if (
                not row.get("evidence_ref")
                or (not frames and not splits)
                or not all(
                    SHA256.fullmatch(v or "")
                    for v in (
                        row.get("dataset_digest"),
                        row.get("manifest_sha256"),
                        *([] if frames else [row.get("metadata_sha256")]),
                        *splits.values(),
                    )
                )
            ):
                raise ValueError(f"복원 근거 또는 전체 해시가 없습니다: {uid}")
            if frames:
                continue
            if set(splits) not in ({"train", "val"}, {"train", "val", "test"}) or (
                identity.split_tag.split("-")[0] != f"s{len(splits)}"
            ):
                raise ValueError(f"릴리스 분할 불일치: {uid}")

    @classmethod
    def load(cls, repo: Path = Path(".")):
        path = repo / REGISTRY
        if not path.exists():
            return cls([], repo)
        doc = read_yaml(path)
        if doc["schema_version"] != 1 or not isinstance(doc["releases"], list):
            raise ValueError("지원하지 않는 릴리스 목록")
        return cls(doc["releases"], repo)

    def candidates(self, ref: str, profile: str | None = None) -> list[dict]:
        return [
            row
            for row in self.rows
            if (not profile or row["profile"] == profile_for(profile))
            and ref
            and ref
            in (
                row["uid"],
                row.get("release_key"),
                row.get("canonical_name"),
                *row["aliases"],
            )
        ]

    def lookup(
        self,
        ref: str,
        *,
        profile: str | None = None,
        uid: str | None = None,
        dataset_digest: str | None = None,
        pointer_commit: str | None = None,
        dvc_pointer: str | None = None,
    ) -> dict:
        matches = self.candidates(ref, profile)
        for key, value in (
            ("uid", uid),
            ("dataset_digest", dataset_digest),
        ):
            if value is not None:
                matches = [row for row in matches if row.get(key) == value]
        if pointer_commit is not None or dvc_pointer is not None:

            def matching_pointer(row):
                source = row.get("replicas", {}).get(ref, row)
                history = row.get("alias_history", {})
                archives = history.values() if ref not in row["aliases"] else [history.get(ref, {})]
                pairs = (
                    (source.get("pointer_commit"), source.get("dvc_pointer")),
                    (source.get("original_pointer_commit"), source.get("original_pointer")),
                    *((a.get("pointer_commit"), a.get("dvc_pointer")) for a in archives),
                )
                return any(
                    path
                    and (pointer_commit is None or pointer_commit == revision)
                    and (
                        dvc_pointer is None
                        or recorded_path(dvc_pointer, self.repo) == recorded_path(path, self.repo)
                    )
                    for revision, path in pairs
                )

            matches = [r for r in matches if matching_pointer(r)]
        if len(matches) != 1 or matches[0]["status"] != "verified":
            raise ValueError(f"확인할 수 없거나 모호한 데이터셋: {ref}")
        return matches[0]

    def resolve(
        self,
        ref: str,
        *,
        profile: str | None = None,
        folder: Path | None = None,
        **evidence,
    ) -> Selection:
        row = self.lookup(ref, profile=profile, **evidence)
        # 동일 콘텐츠를 별도로 보관한 경우에도 당시의 포인터와 검수 ID를 지킨다.
        if ref in row.get("replicas", {}):
            row = {**row, **row["replicas"][ref]}
        elif ref in row.get("alias_history", {}):
            history = row["alias_history"][ref]
            alias = self.repo / history["path"]
            if not alias.is_symlink() or alias.readlink() != Path(row["canonical_name"]):
                raise ValueError(f"이전 이름의 호환 링크를 확인하세요: {ref}")
            row = {**row, "fiftyone": history.get("fiftyone")}
        path = self.repo / row["path"]
        if (
            not path.is_dir()
            or path.is_symlink()
            or not path.resolve().is_relative_to(self.repo.resolve())
        ):
            raise FileNotFoundError(f"릴리스 경로 오류: {path}")
        if folder is not None and recorded_path(folder, self.repo).resolve() != path.resolve():
            raise ValueError("명시한 경로와 릴리스가 다릅니다.")
        meta = path / "metadata.yaml"
        if row["identity"]["target"] != "frames" and (
            sha256_file(meta) != row["metadata_sha256"]
            or (
                (read_yaml(meta).get("name") or path.name)
                not in (*row["aliases"], row["canonical_name"])
            )
        ):
            raise ValueError("원본 metadata와 등록 목록이 다릅니다.")
        pointer = path.with_suffix(".dvc")
        if row.get("dvc_pointer"):
            if pointer != self.repo / row["dvc_pointer"] or (
                sha256_file(pointer) != row["pointer_sha256"]
            ):
                raise ValueError("등록된 DVC 포인터와 다릅니다.")
            outputs = read_yaml(pointer).get("outs") or []
            if (
                len(outputs) != 1
                or outputs[0].get("path") != path.name
                or outputs[0].get("md5") != row.get("pointer_md5")
                or not re.fullmatch(r"[0-9a-f]{32}\.dir", outputs[0].get("md5", ""))
            ):
                raise ValueError("DVC 출력 경로 또는 객체 불일치")
        elif pointer.exists() or pointer.is_symlink():
            raise ValueError("등록하지 않은 DVC 포인터입니다.")
        return Selection(path, row)


def select_dataset(
    ref: str,
    *,
    repo: Path = Path("."),
    profile: str | None = None,
    folder: Path | None = None,
    uid: str | None = None,
    release_key: str | None = None,
) -> Selection:
    """기존 단일 폴더 호출은 유지한다. 키 또는 UID의 실패는 묵인하지 않는다."""
    registry = Registry.load(repo)
    if registry.candidates(ref) or uid or release_key or ref.startswith("ds-") or "/" in ref:
        selected = registry.resolve(ref, profile=profile, folder=folder, uid=uid)
        if release_key and selected.row["release_key"] != release_key:
            raise ValueError("릴리스 키 불일치")
        return selected
    path = dataset_path(ref, profile)
    return Selection(recorded_path(folder, repo) if folder is not None else repo / path)
