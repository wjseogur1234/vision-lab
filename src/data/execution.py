"""Hydra 설정과 실제로 사용할 입력의 대응을 실행 전에 확인한다."""

from pathlib import Path

from data.dataset_input import resolve_image_root
from data.fingerprint import fingerprint
from data.registry import Registry, Selection, select_dataset
from utils.dataset_paths import PROCESSED, directory_for, recorded_path
from utils.file_io import read_json, read_yaml


def legacy_source(ref: str, profile: str | None = None, *, allow_path=False) -> Path:
    """과거 파생본 도구는 원래 이름을 사용한다. 새 키도 동일한 원본으로 연결한다."""
    path = Path(ref)
    if allow_path and path.parent != Path(".") and not ref.startswith(("full/", "smoke/")):
        if path.parent.name not in ("raw", "full", "smoke") or path.parent.parent.name != "processed":
            return path
        profile = path.parent.name
        path = recorded_path(path, Path("."))
        ref = path.name
        if not Registry.load().candidates(ref, profile):
            return path
    selected = select_dataset(ref, profile=profile)
    if not selected.row:
        return selected.folder
    if allow_path and path.is_absolute() and not path.samefile(selected.folder):
        raise ValueError("명시한 원본 경로가 등록 목록과 다릅니다.")
    alias = selected.row["aliases"][0]
    if ref in selected.row["aliases"]:
        alias = ref
    original = selected.folder.with_name(alias)
    if not original.samefile(selected.folder):
        raise ValueError("기존 경로와 릴리스가 다릅니다.")
    return original


def bind_config(config: dict, repo: Path, *, field: str = "dataset_dir") -> dict:
    """Hydra 기본 보간 경로만 바꾼다. 별도로 지정한 경로와 충돌하면 중단한다."""
    ref = config.get("dataset")
    if not ref:
        return config
    profile = config.get("dataset_scope")
    explicit = config.get(field)
    scope = directory_for(profile or "full")
    implied = PROCESSED / scope / ref
    if explicit:
        explicit = str(explicit).replace("data/processed/full/", "data/processed/raw/")
        config = {**config, field: explicit}
    if profile == "full":
        config = {**config, "dataset_scope": scope}
        for key in ("metadata_dir", "output_dir"):
            if config.get(key):
                config[key] = str(config[key]).replace("data/processed/full/", "data/processed/raw/")
    folder = Path(explicit) if explicit and Path(explicit) != implied else None
    selected = select_dataset(
        ref,
        repo=repo,
        profile=profile,
        folder=folder,
        uid=config.get("dataset_uid"),
        release_key=config.get("release_key"),
    )
    if not selected.row:
        return config
    row = selected.row
    result = {
        **config,
        field: row["path"],
        "dataset_scope": directory_for(row["profile"]),
        "dataset_uid": row["uid"],
        "release_key": row["release_key"],
    }
    default_meta = PROCESSED / directory_for(row["profile"]) / "metadata" / ref
    for key in ("metadata_dir", "output_dir"):
        if result.get(key) and recorded_path(result[key], Path(".")) == default_meta:
            result[key] = str(PROCESSED / directory_for(row["profile"]) / "metadata" / selected.name)
    if row["profile"] == "smoke" and (config.get("tracking") or {}).get("kind") == "mlflow":
        raise ValueError("smoke 입력은 정식 평가에 기록할 수 없습니다.")
    return result


def describe(selected: Selection, split: str, part: dict, count: int) -> dict:
    row = selected.row
    return {
        "uid": row["uid"],
        "release_key": row["release_key"],
        "profile": row["profile"],
        "dataset_digest": row["dataset_digest"],
        "split_id": row["split_id"],
        "split": split,
        "split_digest": part["dataset"],
        "input_digest": part["input"],
        "images": count,
        "images_sha256": part["images"],
        "annotations_sha256": part["annotations"],
        "assignment_sha256": part["splits"],
        "dvc_pointer": row.get("dvc_pointer"),
        "pointer_commit": row.get("pointer_commit"),
        "evidence_ref": row["evidence_ref"],
        "path": row["path"],
    }


def bind_training(config: dict, repo: Path, previous: dict | None = None) -> dict:
    selected = select_dataset(
        config["data"],
        repo=repo,
        profile=config.get("dataset_scope"),
        uid=config.get("dataset_uid"),
        release_key=config.get("release_key"),
    )
    if not selected.row:
        if config.get("dataset_inputs") or (previous or {}).get("dataset_inputs"):
            raise ValueError("재개할 릴리스의 검증 근거가 없습니다.")
        return config
    row = selected.row
    if row["profile"] == "smoke" and config.get("purpose") != "smoke":
        raise ValueError("smoke 데이터는 smoke 학습에서만 사용할 수 있습니다.")
    name = selected.name
    yaml_path = repo / config["data_config_dir"] / f"{name}.yaml"
    cfg = read_yaml(yaml_path)
    folder = selected.folder.resolve()
    if Path(cfg["path"]).resolve() != folder:
        raise ValueError("학습 설정과 릴리스 경로 불일치")
    image_root = resolve_image_root(folder).resolve()
    for split in ("train", "val"):
        if (
            Path(cfg[split]).resolve() != image_root
            or (folder / cfg["annotations"][split]).resolve()
            != folder / f"annotations/{split}.json"
        ):
            raise ValueError("학습 이미지 또는 정답 경로 불일치")
    report = selected.verify(root=image_root)
    if cfg["names"] != {i: c[1] for i, c in enumerate(report["classes"])}:
        raise ValueError("학습 클래스 불일치")
    inputs = {
        role: describe(selected, split, report["parts"][split], report["counts"][split])
        for role, split in (("train", "train"), ("validation", "val"))
    }
    if previous:
        saved = previous.get("dataset_inputs") or {}
        for role, item in inputs.items():
            if any(saved.get(role, {}).get(k) != item[k] for k in ("uid", "input_digest")):
                raise ValueError("재개할 학습의 원래 입력이 확인되지 않습니다.")
    return {**config, "data": name, "dataset_inputs": inputs}


def evaluation_input(
    folder: Path,
    repo: Path,
    split: str,
    class_map: dict,
    limit: int | None = None,
) -> dict:
    registry = Registry.load(repo)
    if not registry.candidates(folder.name):
        return {}
    selected = registry.resolve(folder.name, folder=folder)
    report = selected.verify(class_map=class_map)
    count = report["counts"][split]
    if limit and 0 < limit < count:
        # infer.pipeline은 COCO 내보내기 순서의 앞 N장을 사용한다.
        images = read_json(selected.folder / "annotations" / f"{split}.json")["images"]
        report = fingerprint(
            selected.folder,
            split=split,
            image_ids=[i["id"] for i in images[:limit]],
            class_map=class_map,
        )
        count = limit
    return {"evaluation": describe(selected, split, report["parts"][split], count)}
