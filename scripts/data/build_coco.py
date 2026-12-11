import logging
import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from scripts._common import CONFIG_PATH, setup_logging, to_args
from tqdm.contrib.logging import logging_redirect_tqdm

from data.build_coco import (
    dataset_layout,
    free_name,
    load_splits,
    prepare,
    write_config,
    write_dataset,
)

logger = logging.getLogger(__name__)


def _split_plan_path() -> str | None:
    runtime = HydraConfig.get().runtime
    filename = f"splits/{runtime.choices['splits@split_plan']}.yaml"
    for source in runtime.config_sources:
        if source.schema == "file":
            path = (Path(source.path) / filename).resolve()
            if path.is_file():
                root = Path.cwd()
                return str(path.relative_to(root) if path.is_relative_to(root) else path)
    return None


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="build_coco")
def main(cfg):
    paths = ("manifest", "raw_dir", "output_dir", "config_dir")
    args = to_args(cfg, paths=paths)
    setup_logging(args.log_level, args.log_levels)
    splits_file = _split_plan_path()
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
            selected, issues, source_info = prepare(
                args.split_plan,
                split_names,
                split_of,
                args.manifest,
                args.raw_dir,
                args.dataset_folder,
                args.source_category,
                args.background_ratio,
                args.fraction,
                args.seed,
                frames_root=args.output_dir,
            )
            manifest_fields, issue_fields, image_sources, image_root = dataset_layout(
                args.split_plan, source_info, args.raw_dir, args.output_dir, destination,
                args.manifest_fields, args.issue_fields,
            )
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
