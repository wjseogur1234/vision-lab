import logging

import hydra
from scripts._common import CONFIG_PATH, exit_on_error, prep_options
from tqdm.contrib.logging import logging_redirect_tqdm

from workflows.preparation import InvalidPreparationOptions, build_raw_manifests

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="build_raw_manifest")
def main(cfg):
    options = prep_options(cfg, paths=("raw_dir", "output_dir"))
    with (
        exit_on_error(logger, errors=(ValueError,), usage_errors=(InvalidPreparationOptions,)),
        logging_redirect_tqdm(),
    ):
        build_raw_manifests(**options)


if __name__ == "__main__":
    main()
