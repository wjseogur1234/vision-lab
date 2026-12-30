"""FiftyOne 검수 App의 모듈 구조와 컨테이너 연결을 정적으로 검사한다.

`fiftyone`은 `lab`에 없으므로 모듈을 import하지 않고 구문 트리와 설정 파일만 읽는다.
"""

import ast
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / "scripts" / "review" / "fiftyone"

# 모듈별로 import할 수 있는 같은 폴더의 모듈. import는 한 방향만 허용한다.
ALLOWED_LOCAL_IMPORTS = {
    "app": {"common", "ground_truth", "results", "catalog"},
    "catalog": set(),
    "ground_truth": {"common"},
    "results": {"catalog", "common", "sync", "target"},
    "sync": set(),
    "target": {"catalog"},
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


def _bind_mounts():
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    volumes = compose["services"]["fiftyone"]["volumes"]
    return [volume for volume in volumes if isinstance(volume, dict) and volume["type"] == "bind"]


def test_bind_mounts_are_read_only_and_never_created():
    mounts = _bind_mounts()
    assert {mount["target"] for mount in mounts} == {
        "/dataset", "/dataset/annotations", "/audit", "/review", "/review_results.py",
        "/run_archive.py", "/run_catalog.py", "/tracking/run_identity.py", "/mlflow-artifacts",
        "/tracking/review_links.py",
        "/data/processed", "/data/raw", "/registry", "${RAW_DATA_DIR}",
        "/data/processed/full/aihub101-person-s2-location-v1/images",
        "/data/processed/full/aihub101-person-s3-location-v1/images",
    }
    for mount in mounts:
        assert mount["read_only"] is True, mount["target"]
        # 입력이 없을 때 Docker가 root 소유 폴더를 만들지 않게 한다.
        assert mount["bind"]["create_host_path"] is False, mount["target"]


def test_review_reads_training_tables_and_validation_runs_separately():
    sources = {mount["target"]: mount["source"] for mount in _bind_mounts()}
    assert sources["/dataset"] == "./data/processed/full/aihub110-person-100k-long640-s3-v1"
    assert sources["/registry"] == "./data/registry"
    for split in ("s2", "s3"):
        assert sources[f"/data/processed/full/aihub101-person-{split}-location-v1/images"] == "./data/raw"
    assert "aihub110-person-100k-long640-filtered-s2-v1" in sources["/dataset/annotations"]
    assert sources["/dataset/annotations"].startswith("./data/processed/full/")
    assert sources["/tracking/review_links.py"] == "./src/tracking/review_links.py"
    assert sources["/tracking/run_identity.py"] == "./src/tracking/run_identity.py"
    assert sources["/mlflow-artifacts"] == "./outputs/mlflow/artifacts"
    assert "/eval" not in sources
    service = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["fiftyone"]
    assert service["environment"]["MLFLOW_TRACKING_URI"] == "http://mlflow:5000"
    assert sources["/audit"] == (
        "./outputs/fiftyone/audit/train/detect-person-110-100k-640/train-review-v1"
    )


def test_mlflow_plugin_is_loaded_from_the_read_only_review_mount():
    service = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["fiftyone"]
    assert service["environment"]["FIFTYONE_PLUGINS_DIR"] == "/review/plugins"
    plugin = REVIEW / "plugins" / "mlflow_run"
    manifest = yaml.safe_load((plugin / "fiftyone.yml").read_text())
    package = json.loads((plugin / "package.json").read_text())
    assert manifest["name"] == package["name"] == "@vision-lab/mlflow-run"
    assert "resolve_run" in manifest["operators"]
    ast.parse((plugin / "__init__.py").read_text())
    script = (plugin / package["fiftyone"]["script"]).read_text()
    assert "SAMPLES_GRID_ACTIONS" in script and "SAMPLES_VIEWER_ACTIONS" in script
    assert "vision-lab-scores" in script
    assert service["environment"]["REVIEW_SYNC_SECONDS"] == "${REVIEW_SYNC_SECONDS:-15}"


def test_container_runs_app_from_mounted_folder():
    dockerfile = (ROOT / "docker" / "Dockerfile.fiftyone").read_text(encoding="utf-8")

    mounts = {mount["target"]: mount["source"] for mount in _bind_mounts()}
    command = re.search(r'^CMD \["python", "/review/(\S+)"\]$', dockerfile, re.MULTILINE)

    assert command, "Dockerfile.fiftyone must run a script from /review"
    assert (ROOT / mounts["/review"] / command.group(1)) == REVIEW / "app.py"
    assert (ROOT / mounts["/review_results.py"]).is_file()
    # /review_results.py를 찾으려면 루트가 import 경로에 있어야 한다.
    assert re.search(r"\bPYTHONPATH=/(\s|$)", dockerfile)
    assert "PYTHONDONTWRITEBYTECODE=1" in dockerfile
