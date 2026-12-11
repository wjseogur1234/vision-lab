"""가공 데이터셋의 어노테이션과 메타데이터를 저장한다."""

import json
import shutil

from utils.file_io import write_yaml


def write_annotations(path, document):
    # 큰 COCO JSON이라 들여쓰지 않는다. 바이트가 바뀌면 DVC 해시도 바뀌므로 write_json을 쓰지 않는다.
    with path.open("w", encoding="utf-8") as stream:
        json.dump(document, stream, ensure_ascii=False)


def finalize_dataset(temporary, destination, metadata):
    write_yaml(temporary / "metadata.yaml", metadata)

    if destination.exists():
        shutil.rmtree(destination)
    temporary.rename(destination)
