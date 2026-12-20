"""등록한 모델의 추론용 .pt 파일명 미리보기와 내보내기."""

import json
from pathlib import Path

import hydra
from scripts._common import interrupt_on_sigterm, resolve_config

from workflows.export import run_export


@hydra.main(version_base=None, config_path="../../configs/export", config_name="export")
def main(cfg):
    interrupt_on_sigterm()
    result = run_export(resolve_config(cfg), Path.cwd())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
