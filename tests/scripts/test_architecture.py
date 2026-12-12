"""실행 진입점과 라이브러리의 의존 방향을 검사한다."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _imports(tree: ast.Module) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def test_entry_points_do_not_import_other_entry_points():
    scripts = {
        path: ast.parse(path.read_text(encoding="utf-8"))
        for path in (ROOT / "scripts").rglob("*.py")
    }
    entry_points = {
        ".".join(path.relative_to(ROOT).with_suffix("").parts)
        for path, tree in scripts.items()
        if any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body)
    }
    for path, tree in scripts.items():
        for name in _imports(tree):
            assert not any(
                name == entry or name.startswith(entry + ".") for entry in entry_points
            ), (path, name)


def test_architecture_dependency_boundaries():
    forbidden = {
        "utils": {"data", "eval", "infer", "train"},
        "data": {"eval", "infer", "train"},
        "infer": {"data", "train", "eval", "fastapi", "uvicorn"},
        "eval": {"libreyolo"},
        "train": {"data", "infer", "eval"},
    }
    for path in (ROOT / "src").rglob("*.py"):
        package = path.relative_to(ROOT / "src").parts[0]
        imports = _imports(ast.parse(path.read_text(encoding="utf-8")))
        roots = {name.split(".")[0] for name in imports}
        assert not roots & {"scripts", "hydra", "omegaconf", "argparse"}, path
        if package != "workflows":
            assert "workflows" not in roots, path
        assert not roots & forbidden.get(package, set()), path
        if package == "infer" and path.name != "models.py":
            assert "libreyolo" not in roots, path
        if package == "eval":
            for name in imports:
                if name.split(".")[0] == "infer":
                    assert name == "infer.schema" or name.startswith("infer.schema."), (path, name)
