import logging
import sys
from collections import Counter
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from tqdm.contrib.logging import logging_redirect_tqdm

from _common import CONFIG_PATH, setup_logging, to_args
from data.build_coco import (
    collect,
    collect_child_zone,
    free_name,
    load_splits,
    select,
    select_sources,
    write_config,
    write_dataset,
)

logger = logging.getLogger(__name__)


def prepare(args, split_names, split_of):
    child = args.split_plan.get("child_zone")
    if child and Path(args.split_plan["source_manifest"]) != args.manifest:
        raise ValueError("101 manifest가 통합 분할 안과 다릅니다.")
    items, issues = collect(
        args.manifest, args.raw_dir / args.dataset_folder, args.dataset_folder,
        split_names, split_of, args.source_category,
    )
    if not child:
        selected = select(items, split_names, args.background_ratio, args.fraction, args.seed)
        return selected, issues, {
            "dataset_folder": args.dataset_folder,
            "source_manifest": str(args.manifest),
            "source_category": args.source_category,
        }

    child_splits, capture_split = load_splits(child)
    if set(child_splits) != set(split_names):
        raise ValueError("101과 110의 분할 이름이 다릅니다.")
    child_items, child_issues = collect_child_zone(
        Path(child["source_manifest"]), args.raw_dir, child["dataset_folder"],
        split_names, capture_split, child["frames_per_video"],
        args.output_dir / child["frames_folder"] if child.get("frames_folder") else None,
    )
    selected, summary = select_sources(
        {"101": items, "110": child_items}, split_names, args.background_ratio,
        args.fraction, args.seed,
    )
    source_issues = {"101": issues, "110": child_issues}
    provenance = {
        "dataset_folder": [args.dataset_folder, child["dataset_folder"]],
        "source_manifest": {"101": str(args.manifest), "110": child["source_manifest"]},
        "source_category": {"101": args.source_category, "110": "person"},
        "frames_per_video": child["frames_per_video"],
        "source_summary": summary,
        "source_issues": {
            source: dict(Counter(row[1] for row in rows))
            for source, rows in source_issues.items()
        },
    }
    if any(item["row"].get("media_type") == "video_frame"
           for split in child_items.values() for items in split.values() for item in items):
        provenance["frames_folder"] = child["frames_folder"]
    issues = [(*row, source) for source, rows in source_issues.items() for row in rows]
    return selected, issues, provenance


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="build_coco")
def main(cfg):
    paths = ("manifest", "raw_dir", "output_dir", "config_dir")
    args = to_args(cfg, paths=paths)
    setup_logging(args.log_level, args.log_levels)
    splits_file = f"configs/data/{HydraConfig.get().runtime.choices['data@split_plan']}.yaml"
    if not 0 <= args.background_ratio < 1 or not 0 < args.fraction <= 1:
        logger.error("background_ratio는 [0, 1), fraction은 (0, 1] 범위여야 합니다.")
        sys.exit(2)

    if not args.overwrite:
        name = free_name(args.name, args.output_dir, args.config_dir)
        if name != args.name:
            logger.warning("%s이 이미 있어 %s로 만듭니다.", args.name, name)
        args.name = name
    destination = args.output_dir / args.name
    try:
        split_names, split_of = load_splits(args.split_plan)
        logger.info("분할 안: %s (분할 %s, 장소 %d곳)", splits_file, split_names, len(split_of))
        with logging_redirect_tqdm():
            selected, issues, source_info = prepare(args, split_names, split_of)
            combined = "child_zone" in args.split_plan
            manifest_fields = args.manifest_fields + (["source", "video_id"] if combined else [])
            image_sources = []
            image_root = args.raw_dir
            if "frames_folder" in source_info:
                image_sources = [args.raw_dir / name for name in source_info["dataset_folder"]]
                image_sources.append(args.output_dir / source_info["frames_folder"])
                image_root = destination / "images"
                manifest_fields.extend(["media_type", "source_clip", "mp4_index"])
            issue_fields = args.issue_fields + (["source"] if combined else [])
            metadata = write_dataset(
                destination, selected, issues, split_names, args.class_name,
                manifest_fields, issue_fields,
                provenance={
                    "command": " ".join(sys.argv),
                    **source_info,
                    "splits_file": splits_file,
                    "image_root": image_root.as_posix(),
                    "classes": {1: args.class_name},
                    "background_ratio": args.background_ratio,
                    "fraction": args.fraction,
                    "seed": args.seed,
                },
                overwrite=args.overwrite, image_sources=image_sources,
            )
            write_config(
                args.config_dir / f"{args.name}.yaml", destination, image_root,
                split_names, args.class_name,
            )
    except (OSError, ValueError, KeyError) as error:
        logger.error("%s", error)
        sys.exit(1)
    for split, counts in metadata["summary"].items():
        logger.info("%s 결과: %s", split, counts)


if __name__ == "__main__":
    main()
