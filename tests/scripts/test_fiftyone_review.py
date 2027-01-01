"""FiftyOne 검수 App의 모듈 구조와 컨테이너 연결을 정적으로 검사한다.

`fiftyone`은 `lab`에 없으므로 모듈을 import하지 않고 구문 트리와 설정 파일만 읽는다.
"""

import ast
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ROOT / "docker" / "compose.yaml"
REVIEW = ROOT / "scripts" / "review" / "fiftyone"

# 모듈별로 import할 수 있는 같은 폴더의 모듈. import는 한 방향만 허용한다.
ALLOWED_LOCAL_IMPORTS = {
    "app": {"common", "ground_truth", "results", "catalog", "training"},
    "catalog": set(),
    "ground_truth": {"common", "training"},
    "training": set(),
    "results": {"catalog", "common", "sidebar", "sync", "target", "validation"},
    "validation": {"catalog", "target"},
    "sidebar": {"features"},
    "features": set(),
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


def test_validation_can_verify_inputs_but_only_results_builds_views_and_labels():
    modules = _modules()
    readers = {name for name, tree in modules.items() if "review_results" in _top_level_imports(tree)}
    assert readers == {"results", "validation"}
    imports = {
        alias.name for node in ast.walk(modules["validation"])
        if isinstance(node, ast.ImportFrom) and node.module == "review_results"
        for alias in node.names
    }
    assert imports == {
        "evaluation_metadata", "matches_release", "review_metrics", "review_record", "review_release",
    }


def _bind_mounts():
    compose = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    volumes = compose["services"]["fiftyone"]["volumes"]
    return [volume for volume in volumes if isinstance(volume, dict) and volume["type"] == "bind"]


def _sources(mounts):
    # 필수 변수 안내 문구를 제외한 바인드 경로를 비교한다.
    return {
        m["target"]: re.sub(r":\?[^}]+}", "}", m["source"])
        for m in mounts
    }


def test_manual_review_uses_the_two_registered_image_folders():
    # BaseLoader로 !override와 !reset이 있는 파일의 문자열 경로만 읽는다.
    manual = COMPOSE.with_name("compose.fiftyone-manual.yaml")
    services = yaml.load(manual.read_text(), Loader=yaml.BaseLoader)["services"]
    volumes = services["fiftyone"]["volumes"]
    mounts = [m for m in volumes if isinstance(m, dict)]
    assert _sources(mounts) == {
        f"/data/processed/raw/{name}/images": f"${{DATA_DIR}}/processed/raw/{name}/images"
        for name in ("${MIX_VAL_DATASET}", "${AIHUB110_VAL_DATASET}")
    }
    for mount in mounts:
        assert mount["read_only"] == "true"
        assert mount["bind"]["create_host_path"] == "false"


def test_bind_mounts_are_read_only_and_never_created():
    mounts = _bind_mounts()
    assert {mount["target"] for mount in mounts} == {
        "/dataset", "/dataset/annotations", "/audit", "/review", "/review_results.py",
        "/run_archive.py", "/run_catalog.py", "/tracking/run_identity.py", "/mlflow-artifacts",
        "/tracking/review_links.py",
        "/data/processed", "/data/raw", "/registry", "${RAW_DATA_DIR}",
        "/data/processed/raw/aihub101-person-s2-location-v1/images",
        "/data/processed/raw/aihub101-person-s3-location-v1/images",
    }
    for mount in mounts:
        assert mount["read_only"] is True, mount["target"]
        # 입력이 없을 때 Docker가 root 소유 폴더를 만들지 않게 한다.
        assert mount["bind"]["create_host_path"] is False, mount["target"]


def test_review_reads_training_tables_and_validation_runs_separately():
    sources = _sources(_bind_mounts())
    assert sources["/dataset"] == "${REVIEW_BASE_DIR}"
    assert sources["/registry"] == "${DATA_DIR}/registry"
    for split in ("s2", "s3"):
        images = f"/data/processed/raw/aihub101-person-{split}-location-v1/images"
        assert sources[images] == "${DATA_DIR}/raw"
    assert sources["/dataset/annotations"] == "${DATA_DIR}/processed/raw/${REVIEW_DATASET}/annotations"
    assert sources["/tracking/review_links.py"] == "${PROJECT_DIR}/src/tracking/review_links.py"
    assert sources["/tracking/run_identity.py"] == "${PROJECT_DIR}/src/tracking/run_identity.py"
    assert sources["/mlflow-artifacts"] == "${OUTPUTS_DIR}/mlflow/artifacts"
    assert sources["/audit"] == "${REVIEW_AUDIT_DIR}"
    assert "/eval" not in sources


def test_mlflow_plugin_is_loaded_from_the_read_only_review_mount():
    service = yaml.safe_load(COMPOSE.read_text())["services"]["fiftyone"]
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

    mounts = {
        target: source.replace("${PROJECT_DIR}", str(ROOT))
        for target, source in _sources(_bind_mounts()).items()
    }
    command = re.search(r'^CMD \["python", "/review/(\S+)"\]$', dockerfile, re.MULTILINE)

    assert command, "Dockerfile.fiftyone must run a script from /review"
    assert (Path(mounts["/review"]) / command.group(1)).resolve() == REVIEW / "app.py"
    assert Path(mounts["/review_results.py"]).is_file()
    # /review_results.py를 찾으려면 루트가 import 경로에 있어야 한다.
    assert re.search(r"\bPYTHONPATH=/(\s|$)", dockerfile)
    assert "PYTHONDONTWRITEBYTECODE=1" in dockerfile


def test_val_worker_shares_the_validation_volume_without_training_or_audit_mounts():
    overlay = COMPOSE.with_name("compose.fiftyone-val.yaml")
    services = yaml.load(overlay.read_text(), Loader=yaml.BaseLoader)["services"]
    worker = services["fiftyone"]
    assert worker["command"] == ["python", "/review/app.py", "--validation-only"]
    assert all(s["environment"]["FIFTYONE_CATALOG_MODE"] == "val" for s in services.values())
    volumes = worker["volumes"]
    assert "fiftyone-manual-state:/state" in volumes
    inputs = [m for m in volumes if isinstance(m, dict)]
    assert {"/dataset", "/audit"}.isdisjoint(_sources(inputs))
    assert "/data/raw" in _sources(inputs)
    assert not any("/data/processed/raw/" in m["target"] for m in inputs)
    assert {"/registry", "/data/processed", "/mlflow-artifacts", "/review"} <= _sources(inputs).keys()
    assert all(m["read_only"] == "true" and m["bind"]["create_host_path"] == "false"
               for m in inputs)
    assert {v for v in volumes if isinstance(v, str)} == {
        "fiftyone-manual-state:/state",
        "${OUTPUTS_DIR}/fiftyone/val:/outputs/fiftyone/val",
        "${DATA_DIR}/processed/catalog:/data/processed/catalog",
    }
