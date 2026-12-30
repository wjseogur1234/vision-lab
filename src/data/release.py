"""검증된 신규 생성물만 최종 폴더와 학습 설정으로 공개한다."""

import csv
import errno
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from data import build_coco
from data.catalog import refresh_for
from data.fingerprint import fingerprint, sample_id
from data.identity import Identity, build_id
from data.registry import Registry
from utils.dataset_paths import profile_for
from utils.file_io import read_yaml, sha256_file, write_yaml


def check_destination(spec: Identity, output: Path, configs: Path):
    if profile_for(output.name) != spec.profile:
        raise ValueError("생성 프로필과 출력 경로 불일치")
    if Registry.load().candidates(spec.canonical_name, spec.profile):
        raise FileExistsError(f"등록된 릴리스입니다: {spec.release_key}")
    return spec.check_paths(output, configs)


def _enrich_manifest(folder: Path, images: Path):
    manifest = folder / "manifest.csv"
    with (
        manifest.open(encoding="utf-8-sig", newline="") as stream,
        (folder / "enriched.csv").open("x", encoding="utf-8", newline="") as dest,
    ):
        reader = csv.DictReader(stream)
        fields = list(dict.fromkeys([*reader.fieldnames, "sample_id", "image_sha256"]))
        writer = csv.DictWriter(dest, fieldnames=fields)
        writer.writeheader()
        for row in reader:
            name = Path(row["file_name"])
            if name.is_absolute() or ".." in name.parts:
                raise ValueError("이미지 경로 오류")
            row.update(sample_id=sample_id(row), image_sha256=sha256_file(images / name))
            writer.writerow(row)
    (folder / "enriched.csv").replace(manifest)


def publish_release(
    spec: Identity,
    output: Path,
    configs: Path,
    builder,
    *,
    parent: dict | None = None,
) -> dict:
    """생성 작업과 발급을 분리한다. 실패 시 기존 산출물을 건드리지 않는다."""
    folder, config = check_destination(spec, output, configs)
    build = build_id()
    interim = Path("data/interim")
    interim.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=build + "-", dir=interim) as tmp:
        staged = Path(tmp) / spec.canonical_name
        builder(staged)
        meta = read_yaml(staged / "metadata.yaml")
        images = staged / "images"
        local_images = images.is_dir()
        if not local_images:
            images = Path(meta["image_root"])
        _enrich_manifest(staged, images)
        meta["manifest_sha256"] = sha256_file(staged / "manifest.csv")
        meta["image_root"] = str(folder / "images" if local_images else images)
        meta["name"] = spec.canonical_name
        write_yaml(staged / "metadata.yaml", meta)
        report = fingerprint(staged, root=images, group_by="source")
        splits = list(report["counts"])
        if spec.split_tag.split("-")[0] != f"s{len(splits)}" or not {"train", "val"} <= set(splits):
            raise ValueError("실제 분할 수와 이름 불일치")
        if report["classes"] != [(1, spec.target)]:
            raise ValueError("실제 클래스와 이름 불일치")
        if spec.resolution and spec.resolution != f"long{meta['resized_from']['max_side']}":
            raise ValueError("리사이즈 설정 불일치")
        hashes = report["fingerprints"]
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
        plan = Path(meta["splits_file"]) if meta.get("splits_file") else None
        release = {
            "schema_version": 1,
            **spec.fields(),
            "build_id": build,
            "parents": [parent["release_key"]] if parent else [],
            "source_ids": ["aihub:101", "aihub:110"]
            if spec.source == "multisource"
            else [spec.source.replace("aihub", "aihub:")],
            "task": "object-detection",
            "classes": [spec.target],
            "selection": {
                "manifest": "manifest.csv",
                "actual_samples": sum(report["counts"].values()),
            },
            "processing": {
                "pipeline_commit": revision.stdout.strip() if revision.returncode == 0 else None,
                "resize": meta.get("resized_from"),
                "seed": meta.get("seed"),
            },
            "annotations": {"format": "coco", "sha256": report["annotation_hashes"]},
            "shared_images": not local_images or images.is_symlink(),
            "split": {
                "id": "assignment-" + hashes["splits"][:16],
                "assignment": "manifest.csv",
                "actual_counts": report["counts"],
                "plan": str(plan) if plan else None,
                "plan_sha256": sha256_file(plan) if plan else None,
            },
            "fingerprints": hashes,
            "parts": report["parts"],
        }
        write_yaml(staged / "release.yaml", release)
        # 링크는 이동 후의 깊이를 기준으로 다시 만든다.
        if images.is_symlink() and local_images:
            target = images.resolve(strict=True)
            images.unlink()
            images.symlink_to(os.path.relpath(target, folder))
        elif local_images:
            for link in images.iterdir():
                if link.is_symlink():
                    target = link.resolve(strict=True)
                    link.unlink()
                    link.symlink_to(os.path.relpath(target, folder / "images"))
        staged_config = Path(tmp) / "config.yaml"
        build_coco.write_config(
            staged_config, folder, Path(meta["image_root"]), splits, spec.target
        )
        folder.parent.mkdir(parents=True, exist_ok=True)
        config.parent.mkdir(parents=True, exist_ok=True)
        check_destination(spec, output, configs)
        # 학습 설정을 배타적으로 확보해 병렬 실행의 덮어쓰기를 막는다.
        with config.open("xb") as stream:
            try:
                stream.write(staged_config.read_bytes())
                stream.flush()
            except BaseException:
                config.unlink()
                raise
        try:
            try:
                staged.rename(folder)
            except OSError as error:
                if error.errno != errno.EXDEV:
                    raise
                # Docker가 중간 산출물과 결과를 별도로 마운트한 경우다.
                with TemporaryDirectory(dir=output, prefix=".build-") as local:
                    pending = Path(local) / spec.canonical_name
                    shutil.copytree(staged, pending, symlinks=True)
                    pending.rename(folder)
        except BaseException:
            config.unlink()
            raise
    refresh_for(folder)
    return meta
