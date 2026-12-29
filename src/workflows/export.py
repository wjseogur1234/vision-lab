"""로컬 모델 목록 또는 MLflow에서 학습 실행을 골라 추론용 모델을 내보낸다."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from data.dataset_input import resolve_image_root
from data.registry import Registry
from eval.registry import get_model_spec, model_source
from infer.export import write_verified
from infer.schema import ModelSpec
from tracking.layout import token
from tracking.rundir import read_record
from utils.file_io import read_json, read_yaml


def _select(config: dict, repo: Path) -> tuple[ModelSpec, str]:
    model_id = config.get("model_id")
    version = config.get("version")
    alias = config.get("alias")
    if sum(x is not None for x in (model_id, version, alias)) != 1:
        raise ValueError("model_id, version, alias 중 하나만 지정하세요.")
    remote = None
    if model_id is None:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=config["tracking_uri"])
        name = config["model"]
        remote = (
            client.get_model_version_by_alias(name, str(alias))
            if alias is not None
            else client.get_model_version(name, str(version))
        )
        model_id = remote.tags.get("model.id")
        if not model_id:
            raise ValueError("MLflow 버전에 model.id 태그가 없습니다.")

    spec = get_model_spec(repo / config["registry"], str(model_id))
    if spec.train_run_dir is None or spec.role == "initial_baseline":
        raise ValueError("외부 사전학습본은 제외합니다. 학습 실행이 있는 모델을 지정하세요.")
    spec = replace(spec, weights=repo / spec.weights, train_run_dir=repo / spec.train_run_dir)
    source = model_source(spec)
    digest = source["sha256"]
    if remote is not None and (
        str(remote.version) != spec.registry_version
        or remote.tags.get("model.weights_sha256") != digest
        or (repo / remote.tags.get("model.weights", "")).resolve() != spec.weights.resolve()
    ):
        raise ValueError("MLflow 버전, 경로 또는 해시가 로컬 모델과 다릅니다.")
    return replace(spec, weights_sha256=digest), source["run_id"]


def _check_source(spec: ModelSpec, record: dict, checkpoint: dict) -> None:
    if (
        record.get("kind") != "train"
        or record.get("status") != "completed"
        or record.get("experiment_status") == "invalid"
        or record["model"] != spec.model
        or checkpoint.get("task") != "detect"
        or f"{checkpoint['model_family']}-{checkpoint['size']}" != spec.model
    ):
        raise ValueError("완료한 학습 기록과 모델 구성이 일치하는지 확인하세요.")
    pointer = spec.weights.with_suffix(".pt.dvc")
    if pointer.is_file():
        doc = read_yaml(pointer)
        meta = doc["meta"]
        source = meta["source"]
        if (
            doc["outs"][0]["path"] != spec.weights.name
            or meta["model_id"] != spec.model_id
            or source["run_id"] != record["run_id"]
            or source["sha256"] != spec.weights_sha256
            or source["checkpoint_epoch_index"] != checkpoint.get("epoch")
            or meta["training"]["dataset"] != record["dataset"]["name"]
            or meta["training"]["batch"] != record["training"]["batch"]
        ):
            raise ValueError("DVC 포인터와 모델의 학습 출처가 다릅니다.")


def release_filename(
    record: dict, checkpoint: dict, *, variant: str | None, include_batch: bool
) -> str:
    """저장 파일의 0부터 세는 epoch를 사용한다. 선택 구간의 끝과 구분한다."""
    parts = [token(record["dataset"]["name"]), "finetuned"]
    if variant is not None:
        parts.append(token(variant))
    parts.append(token(record["model"]))
    step, epoch = checkpoint.get("global_step"), checkpoint.get("epoch")
    if isinstance(step, int) and not isinstance(step, bool) and step > 0:
        parts.append(f"{step}step")
    elif isinstance(epoch, int) and not isinstance(epoch, bool) and epoch >= 0:
        parts.append(f"{epoch + 1}ep")
    else:
        raise ValueError("학습 스텝 또는 실제 에폭을 확인할 수 없습니다.")
    if include_batch:
        batch = record["training"]["batch"]
        if not isinstance(batch, int) or isinstance(batch, bool) or batch < 1:
            raise ValueError("학습 배치 크기를 확인할 수 없습니다.")
        parts.append(f"bs{batch}")
    return "_".join(parts) + ".pt"


def _images(options: dict, repo: Path) -> list[Path]:
    paths = options["images"]
    if paths:
        if not isinstance(paths, list):
            raise ValueError("verification.images는 이미지 경로 목록으로 지정하세요.")
        return [repo / p for p in paths]

    # 검증셋에서 정답이 가장 많은 장면, 중간 장면, 배경 장면을 재현 가능하게 선택한다.
    ref = str(options["dataset_dir"])
    registry = Registry.load(repo)
    if registry.candidates(ref) or ref.startswith(("ds-", "full/", "smoke/")):
        root = registry.resolve(ref).folder
    else:
        root = repo / ref
    media = resolve_image_root(root)
    ann = read_json(root / "annotations/val.json")
    counts = Counter(a["image_id"] for a in ann["annotations"])
    images = ann["images"]
    if not images:
        raise ValueError("검증셋이 비어 있습니다.")
    chosen = (
        max(images, key=lambda image: counts[image["id"]]),
        images[len(images) // 2],
        min(images, key=lambda image: counts[image["id"]]),
    )
    return list(dict.fromkeys(media / image["file_name"] for image in chosen))


def run_export(config: dict, repo: Path) -> dict:
    """미리보기에서는 디렉터리를 생성하거나 모델 추론을 실행하지 않는다."""
    if not isinstance(config["dry_run"], bool) or not isinstance(config["include_batch"], bool):
        raise TypeError("dry_run과 include_batch는 true 또는 false로 지정하세요.")
    spec, run_id = _select(config, repo)
    record = read_record(spec.train_run_dir)
    checkpoint = torch.load(spec.weights, map_location="cpu", weights_only=True, mmap=True)
    _check_source(spec, record, checkpoint)
    filename = release_filename(
        record, checkpoint, variant=config["variant"], include_batch=config["include_batch"]
    )
    folder = (repo / config["output_dir"]).resolve()
    for protected in ("weights", "data", "outputs/runs", "outputs/workspace", "outputs/mlflow", ".dvc"):
        if folder.is_relative_to((repo / protected).resolve()):
            raise ValueError(f"내보내기 경로를 변경하세요. 보호 대상 폴더입니다: {folder}")
    target = folder / filename
    result = {
        "model_id": spec.model_id,
        "registry_version": spec.registry_version,
        "run_id": run_id,
        "source_sha256": spec.weights_sha256,
        "output": str(target),
        "dry_run": config["dry_run"],
        "exists": target.exists() or target.is_symlink(),
    }
    if config["dry_run"]:
        return result
    if result["exists"]:
        raise FileExistsError(target)
    paths = _images(config["verification"], repo)
    result.update(write_verified(spec, checkpoint, target, paths, config["device"]))
    result["exists"] = True
    return result
