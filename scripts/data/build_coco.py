import logging
import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from scripts._common import CONFIG_PATH, prep_options
from tqdm.contrib.logging import logging_redirect_tqdm

from workflows.preparation import InvalidPreparationOptions, build_coco_dataset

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
    options = prep_options(cfg, paths=paths)
    try:
        with logging_redirect_tqdm():
            metadata = build_coco_dataset(
                **options, splits_file=_split_plan_path(), command=" ".join(sys.argv)
            )
    except InvalidPreparationOptions as error:
        logger.error("%s", error)
        sys.exit(2)
    except (OSError, ValueError, KeyError) as error:
        logger.error("%s", error)
        sys.exit(1)
    for split, counts in metadata["summary"].items():
        logger.info("%s 결과: %s", split, counts)


if __name__ == "__main__":
    main()
