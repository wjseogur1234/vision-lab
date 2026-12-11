"""Phase 2 Hydra 설정 조합 및 모듈 의존성 경계 테스트."""

import ast
from pathlib import Path

from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[3]


def _imports_in_tree(directory: Path) -> set[str]:
    names: set[str] = set()
    for path in directory.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    names.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split(".")[0])
    return names


def test_hydra_configs_compose():
    with initialize_config_dir(config_dir=str(ROOT / "configs/prep"), version_base=None):
        v_cfg = compose(config_name="validate_dataset")
        assert v_cfg.dataset == "detect-person-all-640"
        assert v_cfg.output_dir == "outputs/runs/detect/eval/data/detect-person-all-640"
        m_cfg = compose(config_name="build_metadata")
        assert m_cfg.enrich_raw_meta is True

    with initialize_config_dir(config_dir=str(ROOT / "configs/infer"), version_base=None):
        i_cfg = compose(config_name="inference")
        assert i_cfg.inference.imgsz == 640
        assert i_cfg.inference.iou == 0.6
        assert i_cfg.output_root == "outputs/runs/detect/infer"

    with initialize_config_dir(config_dir=str(ROOT / "configs/eval"), version_base=None):
        e_cfg = compose(config_name="evaluate")
        assert e_cfg.eval.conf_fixed == 0.25
        assert e_cfg.eval.iou_match == 0.50
        assert e_cfg.output_root == "outputs/runs/detect/eval"
        assert e_cfg.tracking.experiment == "person-detection/eval"
        c_cfg = compose(config_name="compare")
        assert c_cfg.output_root == "outputs/runs/detect/eval/compare"


def test_architecture_dependency_boundaries():
    utils_imports = _imports_in_tree(ROOT / "src/utils")
    assert not (utils_imports & {"data", "eval", "infer", "train"})

    data_imports = _imports_in_tree(ROOT / "src/data")
    assert not (data_imports & {"eval", "infer", "train"})

    # infer는 다른 도메인 패키지·API framework에 의존하지 않는다(IN-9, API-2)
    inf_imports = _imports_in_tree(ROOT / "src/infer")
    assert not (inf_imports & {"data", "train", "eval", "fastapi", "uvicorn", "hydra"})

    # libreyolo는 infer.models만 import한다
    for path in (ROOT / "src/infer").rglob("*.py"):
        if path.name != "models.py":
            tree = ast.parse(path.read_text(encoding="utf-8"))
            mods = {
                (n.module or "").split(".")[0]
                for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom)
            } | {
                a.name.split(".")[0]
                for n in ast.walk(tree)
                if isinstance(n, ast.Import)
                for a in n.names
            }
            assert "libreyolo" not in mods

    # eval은 libreyolo와 infer.models/pipeline에 의존하지 않는다
    eval_imports = _imports_in_tree(ROOT / "src/eval")
    assert "libreyolo" not in eval_imports
    assert "hydra" not in eval_imports

    # train은 infer, eval을 import하지 않는다
    train_imports = _imports_in_tree(ROOT / "src/train")
    assert not (train_imports & {"infer", "eval"})
