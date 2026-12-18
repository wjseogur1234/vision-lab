import logging

import hydra
from scripts._common import CONFIG_PATH, exit_on_error, prep_options

from workflows.preparation import propose_splits

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="propose_splits")
def main(cfg):
    options = prep_options(cfg, paths=("manifest", "output"))
    with exit_on_error(logger, "분할 안 생성 실패"):
        propose_splits(**options)


if __name__ == "__main__":
    main()
