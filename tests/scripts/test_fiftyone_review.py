"""FiftyOne 검수 App의 모듈 구조와 컨테이너 연결을 정적으로 검사한다.

`fiftyone`은 `lab`에 없으므로 모듈을 import하지 않고 구문 트리와 설정 파일만 읽는다.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / "scripts" / "review" / "fiftyone"

# 모듈별로 import할 수 있는 같은 폴더의 모듈. import는 한 방향만 허용한다.
ALLOWED_LOCAL_IMPORTS = {
    "app": {"common", "ground_truth", "results"},
    "ground_truth": {"common"},
    "results": {"common"},
    "common": set(),
}


def _modules():
    return {path.stem: ast.parse(path.read_text(encoding="utf-8")) for path in REVIEW.glob("*.py")}


def _top_level_imports(tree):
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_review_modules_match_expected_layout():
    assert set(_modules()) == set(ALLOWED_LOCAL_IMPORTS)


def test_review_imports_point_one_way():
    modules = _modules()
    for name, tree in modules.items():
        local = _top_level_imports(tree) & set(modules)
        assert local <= ALLOWED_LOCAL_IMPORTS[name], (name, local)


def test_only_app_defines_main():
    for name, tree in _modules().items():
        defines_main = any(
            isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body
        )
        assert defines_main == (name == "app"), name


def test_only_results_imports_review_results():
    for name, tree in _modules().items():
        assert ("review_results" in _top_level_imports(tree)) == (name == "results"), name


def test_container_runs_app_from_mounted_folder():
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    dockerfile = (ROOT / "docker" / "Dockerfile.fiftyone").read_text(encoding="utf-8")

    mounts = {
        target: source for source, target in re.findall(r"-\s+\./(\S+?):(/\S+?):ro\b", compose)
    }
    command = re.search(r'^CMD \["python", "/review/(\S+)"\]$', dockerfile, re.MULTILINE)

    assert command, "Dockerfile.fiftyone must run a script from /review"
    assert (ROOT / mounts["/review"] / command.group(1)) == REVIEW / "app.py"
    assert (ROOT / mounts["/review_results.py"]).is_file()
    # /review_results.py를 찾으려면 루트가 import 경로에 있어야 한다.
    assert re.search(r"\bPYTHONPATH=/(\s|$)", dockerfile)
    assert "PYTHONDONTWRITEBYTECODE=1" in dockerfile
