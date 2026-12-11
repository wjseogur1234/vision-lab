import logging
import sys
import xml.etree.ElementTree as ET

import hydra
from tqdm.contrib.logging import logging_redirect_tqdm

from scripts._common import CONFIG_PATH, setup_logging, to_args
from data.raw_manifest import find_dataset_root, write_manifest

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="build_raw_manifest")
def main(cfg):
    args = to_args(cfg, paths=("raw_dir", "output_dir"))
    setup_logging(args.log_level, args.log_levels)
    datasets = [str(name).zfill(3) for name in args.dataset]
    unknown = set(datasets) - set(args.known_datasets)
    if unknown:
        logger.error("알 수 없는 dataset: %s", sorted(unknown))
        sys.exit(2)
    for dataset in dict.fromkeys(datasets):
        destination = args.output_dir / dataset / "manifest.csv"
        try:
            root = find_dataset_root(args.raw_dir, dataset)
            with logging_redirect_tqdm():
                rows = write_manifest(
                    root, dataset, destination, args.fields, args.image_suffixes, args.time_of_day
                )
        except (OSError, ValueError, KeyError, ET.ParseError) as error:
            logger.error("%s: %s", dataset, error)
            sys.exit(1)
        summary = ", ".join(f"{status}={count}" for status, count in sorted(rows.items()))
        logger.info("%s: %s", destination, summary)


if __name__ == "__main__":
    main()
