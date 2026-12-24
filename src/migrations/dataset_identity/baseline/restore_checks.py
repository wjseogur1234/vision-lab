import csv
import json
import os
from pathlib import Path as P

from data.fingerprint import fingerprint
from utils.file_io import read_yaml, sha256_file

base = P("outputs/inventory")
bak = base / "recovery-b2242be"


def snapshot(folder):
    return {
        str(p.relative_to(folder)): ("link:" + os.readlink(p) if p.is_symlink() else sha256_file(p))
        for p in sorted(folder.rglob("*"))
        if p.is_symlink() or p.is_file()
    }


def use_restore():
    root = bak / "restore"
    for ds in csv.DictReader((base / "datasets.csv").open()):
        path = P(ds["path"])
        src = bak / "snapshot" / path
        dest = root / path
        if not ds["pointer"]:
            if not dest.is_symlink():
                dest.symlink_to(os.path.relpath(src, dest.parent), target_is_directory=True)
            continue
        for link in src.rglob("*"):
            if not link.is_symlink():
                continue
            target = dest / link.relative_to(src)
            target.parent.mkdir(exist_ok=True, parents=True)
            if not target.is_symlink():
                target.symlink_to(link.readlink(), target_is_directory=True)
            assert target.readlink() == link.readlink()
    for sub in ("data/raw",):
        if not (root / sub).is_symlink():
            (root / sub).symlink_to(
                os.path.relpath(bak / "snapshot" / sub, (root / sub).parent),
                target_is_directory=True,
            )


def check():
    for ds in csv.DictReader((base / "datasets.csv").open()):
        path = P(ds["path"])
        dest = bak / "snapshot" / path
        before = snapshot(path)
        assert before == snapshot(dest), path
        if ds["pointer"]:
            assert before == snapshot(bak / "restore" / path), path
        report = {
            "files": len(before),
            "links": {k: v for k, v in before.items() if v.startswith("link:")},
            "tree": __import__("hashlib")
            .sha256(json.dumps(before, sort_keys=True).encode())
            .hexdigest(),
        }
        print(path.name, len(before), flush=True)
        (base / "trees" / (path.name + ".json")).write_text(json.dumps(report, indent=2))


def restored():
    for ds in csv.DictReader((base / "datasets.csv").open()):
        if ds["kind"] != "coco":
            continue
        path = bak / "restore" / ds["path"]
        m = read_yaml(path / "metadata.yaml")
        if not m.get("resized_from"):
            continue
        if not path.is_symlink():
            images = path / "images"
        else:
            images = path.resolve() / "images"
        rep = fingerprint(path, root=images, group_by="source", strict=False)
        (base / "restored" / (path.name + ".json")).write_text(json.dumps(rep, indent=2))
        print(path.name, rep["fingerprints"]["dataset"][:12], flush=True)


def main():
    for d in ("trees", "restored"):
        (base / d).mkdir(exist_ok=True)
    (bak / "restore/data/processed/smoke").mkdir(exist_ok=True)
    use_restore()
    check()
    restored()


if __name__ == "__main__":
    main()
