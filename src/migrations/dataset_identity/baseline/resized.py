import csv
import json
import traceback
from pathlib import Path as P

from data.fingerprint import digest, fingerprint
from utils.file_io import read_yaml, sha256_file

base = P("outputs/inventory")
bak = base / "recovery-b2242be"
target = base / "checks"


def main():
    target.mkdir(exist_ok=True)
    for ds in csv.DictReader((base / "datasets.csv").open()):
        name = ds["name"]
        p = P(ds["path"])
        meta = read_yaml(p / "metadata.yaml") if ds["kind"] == "coco" else {}
        if not (meta.get("resized_from") or ds["kind"] == "frames"):
            continue
        if (target / (name + ".json")).exists():
            continue
        try:
            if not meta:
                rows = []
                for file in sorted(p.rglob("*")):
                    if not file.is_file():
                        continue
                    h = sha256_file(file)
                    assert h == sha256_file(bak / "snapshot" / file)
                    if ds["pointer"]:
                        assert h == sha256_file(bak / "restore" / file)
                    rows.append((str(file.relative_to(p)), h))
                report = {"frames": len(rows), "images": digest(rows)}
            else:
                report = fingerprint(p, group_by="source", strict=False)
                assert report["max_side"] == meta["resized_from"]["max_side"]
            (target / (name + ".json")).write_text(json.dumps(report, indent=2))
            print(
                name,
                report.get("cross_split_images"),
                report.get("cross_split_groups"),
                report.get("frames"),
                flush=True,
            )
        except (OSError, ValueError, KeyError, AssertionError):
            traceback.print_exc(limit=3)
            raise


if __name__ == "__main__":
    main()
