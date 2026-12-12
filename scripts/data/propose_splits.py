import hydra
from scripts._common import CONFIG_PATH, prep_options

from workflows.preparation import propose_splits


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="propose_splits")
def main(cfg):
    options = prep_options(cfg, paths=("manifest", "output"))
    propose_splits(**options)


if __name__ == "__main__":
    main()
