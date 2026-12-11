"""가공 데이터셋의 어노테이션과 메타데이터를 저장한다."""

import json
import shutil

import yaml


def write_annotations(path, document):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(document, stream, ensure_ascii=False)


def finalize_dataset(temporary, destination, metadata):
    with (temporary / "metadata.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(metadata, stream, allow_unicode=True, sort_keys=False)

    if destination.exists():
        shutil.rmtree(destination)
    temporary.rename(destination)
