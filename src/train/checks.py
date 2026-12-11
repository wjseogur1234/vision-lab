from pathlib import Path

import yaml


def check_dataset(data_yaml: Path, raw_dir: Path) -> Path:
    if not data_yaml.is_file():
        raise FileNotFoundError(f"데이터셋 YAML이 없습니다: {data_yaml}")
    with data_yaml.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or not config.get("path"):
        raise ValueError(f"데이터셋 YAML에 path가 없습니다: {data_yaml}")
    dataset_dir = Path(config["path"])
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"데이터셋 폴더가 없습니다: {dataset_dir}")

    annotations = config.get("annotations")
    if not isinstance(annotations, dict) or not annotations:
        raise ValueError(f"데이터셋 YAML에 annotations가 없습니다: {data_yaml}")
    for split, rel_path in annotations.items():
        ann_path = dataset_dir / rel_path
        if not ann_path.is_file():
            raise FileNotFoundError(f"{split} COCO JSON이 없습니다: {ann_path}")

    if not raw_dir.is_dir():
        raise FileNotFoundError(f"원본 폴더가 없습니다: {raw_dir}")
    entries = [path for path in sorted(raw_dir.iterdir()) if not path.name.startswith(".")]
    if not entries:
        raise FileNotFoundError(f"{raw_dir}에 데이터셋 링크가 없습니다.")
    for entry in entries:
        if not entry.is_symlink():
            raise ValueError(
                f"{entry}는 심볼릭 링크가 아닙니다. 직접 마운트하면 탐색이 오래 걸립니다."
            )
        if not entry.exists():
            raise FileNotFoundError(f"원본 링크 대상이 없습니다: {entry} -> {entry.readlink()}")
    return dataset_dir
