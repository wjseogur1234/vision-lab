import logging
import sys

import hydra
from scripts._common import CONFIG_PATH, prep_options
from tqdm.contrib.logging import logging_redirect_tqdm

from workflows.preparation import InvalidPreparationOptions, build_raw_manifests

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="build_raw_manifest")
def main(cfg):
    options = prep_options(cfg, paths=("raw_dir", "output_dir"))
    try:
        with logging_redirect_tqdm():
            build_raw_manifests(**options)
    except InvalidPreparationOptions as error:
        logger.error("%s", error)
        sys.exit(2)
    except ValueError as error:
        logger.error("%s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
