import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from scripts._common import CONFIG_PATH, command_line, exit_on_error, prep_options
from tqdm.contrib.logging import logging_redirect_tqdm

from utils.dataset_paths import dataset_scope, profile_for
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
    overrides = {arg.split("=", 1)[0] for arg in HydraConfig.get().overrides.task}
    scope = dataset_scope(cfg.name) if cfg.name else cfg.dataset_scope
    if "dataset_scope" not in overrides:
        cfg.dataset_scope = scope
    paths = ("manifest", "raw_dir", "output_dir", "config_dir", "frames_root")
    options = prep_options(cfg, paths=paths)
    options["profile"] = profile_for(options.pop("dataset_scope"))
    if cfg.name and "release" in overrides:
        raise InvalidPreparationOptions("기존 name과 신규 release를 함께 쓸 수 없습니다.")
    if "output_dir" in overrides and "frames_root" not in overrides:
        options["frames_root"] = options["output_dir"]
    with (
        exit_on_error(logger, usage_errors=(InvalidPreparationOptions,)),
        logging_redirect_tqdm(),
    ):
        metadata = build_coco_dataset(
            **options, splits_file=_split_plan_path(), command=command_line()
        )
    for split, counts in metadata["summary"].items():
        logger.info("%s 결과: %s", split, counts)


if __name__ == "__main__":
    main()
