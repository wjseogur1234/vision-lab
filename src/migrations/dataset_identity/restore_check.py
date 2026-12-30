"""빈 임시 공간에서 현행 포인터와 별도 보존본만으로 전체 경로를 복원한다."""

import shutil
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

from src.migrations.dataset_identity.batches import BACKUP, BASE, require
from src.migrations.dataset_identity.links import materialize
from src.migrations.dataset_identity.physical import dvc, new_store, tree
from src.migrations.dataset_identity.plan import PLAN, STATE

from data.registry import REGISTRY, Registry
from utils.file_io import read_csv, read_json, read_yaml, sha256_file, write_json


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def main():
    moves = read_csv(PLAN)
    require(all(r["physical_status"] in {"held", "renamed"} for r in moves), "이동 중입니다.")
    current = Registry.load()
    registered = {Path(r["path"]): r.get("dvc_pointer") for r in current.rows}
    aliases = {
        Path(history["path"]): Path(row["path"])
        for row in current.rows
        for history in row.get("alias_history", {}).values()
    }
    # 이전 전환 계획은 당시의 기록이다. 사용 종료한 표본은 복원하지 않는다.
    if not any(row["profile"] == "smoke" for row in current.rows):
        moves = [r for r in moves if r["profile"] != "smoke"]
    evidence = {}
    with TemporaryDirectory(dir=STATE) as tmp:
        dest = Path(tmp) / "workspace"
        new_store(dest)
        copy(REGISTRY, dest / REGISTRY)
        paths = {}
        pointers = list(Path("configs/data").glob("*.yaml.dvc"))
        for row in moves:
            old = Path(row["old_path"])
            if old in aliases:
                # 옛 데이터 포인터를 현재 작업 공간에 체크아웃하면 호환 링크와 충돌한다.
                continue
            folder = Path(row["new_path"]) if row["physical_status"] == "renamed" else old
            paths[old] = folder
            # 이관 계획을 만든 뒤 새로 등록한 포인터도 복원한다.
            if folder in registered:
                if pointer := registered[folder]:
                    pointers.append(Path(pointer))
            elif row["dvc_pointer"]:
                pointers.append(folder.with_suffix(".dvc"))
        for pointer in pointers:
            copy(pointer, dest / pointer)
        dvc(dest, "checkout")
        require(dvc(dest, "status", "--json").strip() == "{}", "복원 DVC 상태 오류")
        print("포인터 복원", len(pointers), flush=True)
        shutil.copytree(BACKUP / "configs/prep", dest / "configs/prep")
        snapshot = BACKUP / "snapshot"
        (dest / "data/raw").symlink_to((snapshot / "data/raw").absolute(), target_is_directory=True)
        metadata = Path("data/processed/full/metadata")
        shutil.copytree(snapshot / metadata, dest / metadata, symlinks=True)
        for old, folder in paths.items():
            restored = dest / folder
            kind = "DVC"
            if not folder.with_suffix(".dvc").is_file():
                shutil.copytree(snapshot / old, restored, symlinks=True)
                kind = "보존본"
            elif old == folder:
                # 기존 이력이 유지된 미전환본의 공유 링크도 복구한다.
                links = read_json(BASE / "trees" / (old.name + ".json"))["links"]
                for rel, link in links.items():
                    p = restored / rel
                    p.parent.mkdir(exist_ok=True, parents=True)
                    p.symlink_to(link.removeprefix("link:"), target_is_directory=True)
            evidence[old.name] = {"method": kind, "path": str(folder)}
            source = Path("configs/data") / (old.name + ".yaml")
            if not (BACKUP / source).is_file():
                continue
            if not (dest / source).is_file():
                copy(BACKUP / source, dest / source)
            target = source.with_name(folder.name + ".yaml")
            if not (dest / target).is_file():
                (dest / target).write_text(
                    (dest / source).read_text().replace(str(old), str(folder))
                )
            for config in {source, target}:
                require(sha256_file(config) == sha256_file(dest / config), "복원 YAML 불일치")
        for old, folder in aliases.items():
            config = Path("configs/data") / (old.name + ".yaml")
            if not (dest / config).is_file():
                copy(BACKUP / config, dest / config)
            require(sha256_file(config) == sha256_file(dest / config), "이전 YAML 복원 오류")
            evidence[old.name] = {"method": "호환 링크", "path": str(folder)}
        with chdir(dest):
            registry = Registry.load()
            made = materialize(registry, apply=True)
            require(not materialize(registry), "복원 링크 미완료")
            for link in Path("data/processed").rglob("*"):
                if link.is_symlink():
                    require(link.exists(), f"복구 링크 단절: {link}")
            for row in registry.rows:
                require(
                    registry.resolve(row["uid"]).folder.samefile(row["path"]),
                    "복원된 UID 조회 오류",
                )
            for old, folder in aliases.items():
                require(old.is_symlink() and old.samefile(folder), "호환 링크 복원 오류")
                require(registry.resolve(old.name).folder.samefile(folder), "별칭 조회 오류")
        for old, folder in paths.items():
            require((dest / old).samefile(dest / folder), "이전 경로 오류")
            expected = read_json(BASE / "trees" / (old.name + ".json"))["tree"]
            require(tree(dest / folder) == expected, f"복원 바이트 또는 링크 불일치: {folder}")
            evidence[old.name]["tree"] = expected
            config = dest / "configs/data" / (folder.name + ".yaml")
            if config.is_file():
                cfg = read_yaml(config)
                for split, rel in cfg["annotations"].items():
                    root = dest / Path(cfg[split]).relative_to("/app")
                    require(root.is_dir(), "학습 이미지 원본 단절")
                    for image in read_json(dest / folder / rel)["images"]:
                        require((root / image["file_name"]).is_file(), "복원된 COCO 이미지 누락")
        write_json(
            STATE / ("restored-current.json" if aliases else "restored.json"),
            {
                "pointers": len(pointers),
                "links": len(made),
                "datasets": evidence,
            },
        )
        print("복원 검증 통과", len(paths), "링크", len(made))


if __name__ == "__main__":
    main()
