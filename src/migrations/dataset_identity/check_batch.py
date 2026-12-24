"""배치별로 저장 경로와 신규 입력을 검증한다. 원본 데이터는 읽기만 한다."""

import sys
from pathlib import Path

from data.registry import Registry
from tracking.provenance import dataset_hash_source
from train.checks import check_dataset
from utils.dataset_paths import recorded_path
from utils.file_io import read_csv, read_yaml, sha256_file, write_json


def main(batch):
    base = Path("outputs/inventory") / batch
    repo = Path.cwd()
    registry = Registry.load(repo)
    verified = []
    for record in read_csv(base / "validation.csv"):
        if record["status"] != "verified":
            if registry.candidates(record["name"]):
                raise ValueError("보류 입력이 활성화됐습니다.")
            continue
        name = record["name"]
        current = registry.resolve(name)
        row = current.row
        for ref in [row["canonical_name"], row["uid"], row["release_key"]]:
            resolved = registry.resolve(ref)
            assert resolved.row["uid"] == record["uid"]
            assert resolved.row["dataset_digest"] == record["digest"]
        old = recorded_path(f"/app/data/processed/{name}", repo)
        assert old.samefile(current.folder)
        if row["identity"]["target"] == "person":
            assert check_dataset(
                repo / "configs/data" / (name + ".yaml"), repo / "data/raw"
            ).samefile(old)
            if row["profile"] == "smoke" and batch == "A":
                assert current.verify()["fingerprints"] == row["fingerprints"]
            assert sha256_file(current.folder / "manifest.csv") == row["manifest_sha256"]
            m = read_yaml(current.folder / "metadata.yaml")
            assert m["name"] == name
        assert dataset_hash_source(old) == (row["dataset_hash"], row["hash_source"])
        if row["dvc_pointer"]:
            original = recorded_path(f"/app/data/processed/{name}.dvc", repo)
            assert original.is_file()
        verified.append(
            {
                "name": name,
                "uid": record["uid"],
                "hash_source": row["hash_source"],
                "digest": row["dataset_digest"],
            }
        )
        print(name, row["uid"], flush=True)
    write_json(base / "lookup.json", verified)


if __name__ == "__main__":
    main(sys.argv[1])
