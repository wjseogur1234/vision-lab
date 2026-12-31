"""환경 예시와 브라우저 주소, 작업 YAML의 API 주소를 검사한다."""

import re
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
DOCKER = ROOT / "docker"


def _template_keys(path):
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            assert not re.search(r"\b[A-Z][A-Z_0-9]*\s*=", line)
            continue
        assert re.fullmatch(r"[A-Z][A-Z_0-9]*=", line)
        key = line[:-1]
        assert key not in keys
        keys.add(key)
    return keys


def test_root_environment_template_declares_only_used_empty_keys():
    keys = _template_keys(ROOT / ".env.example")
    assert not (DOCKER / ".env.example").exists()
    assert not (ROOT / "configs" / ".env.example").exists()
    references = set()
    for path in DOCKER.glob("compose*.yaml"):
        references.update(re.findall(r"\$\{([A-Z][A-Z0-9_]*)", path.read_text()))
    # Compose 파일 선택과 격리 사본 이름은 YAML을 읽기 전에 쓰인다.
    assert keys == references | {"COMPOSE_FILE", "MIGRATION_COPY"}


def test_compose_only_passes_selected_variables_to_services():
    for path in DOCKER.glob("compose*.yaml"):
        services = yaml.load(path.read_text(), Loader=yaml.BaseLoader)["services"]
        for service in services.values():
            assert "env_file" not in service
            assert not {"RAW_DATA_DIR", "BACKUP_DIR", "COMPOSE_FILE"} & set(service.get("environment", {}))


def test_lab_and_fiftyone_build_with_the_same_host_ids():
    services = yaml.safe_load((DOCKER / "compose.yaml").read_text())["services"]
    for name in ("lab", "fiftyone"):
        build = services[name]["build"]
        assert build["args"] == {"UID": "${UID:-1000}", "GID": "${GID:-1000}"}
    image = (DOCKER / "Dockerfile.fiftyone").read_text()
    assert 'chown "${UID}:${GID}" /state' in image
    assert "USER ${UID}:${GID}" in image.splitlines()


def test_isolated_migration_always_uses_its_local_mlflow_server():
    override = yaml.load((DOCKER / "compose.isolate.yaml").read_text(), Loader=yaml.BaseLoader)
    lab = override["services"]["lab"]
    assert lab["network_mode"] == "none"
    assert lab["environment"]["MLFLOW_TRACKING_URI"] == "http://127.0.0.1:5500"


def test_compose_passes_app_addresses_and_keeps_fixed_local_ports():
    services = yaml.safe_load((DOCKER / "compose.yaml").read_text())["services"]
    assert services["mlflow"]["ports"] == ["127.0.0.1:5000:5000"]
    assert services["fiftyone"]["ports"] == ["127.0.0.1:5151:5151"]
    manual = yaml.load((DOCKER / "compose.fiftyone-manual.yaml").read_text(), Loader=yaml.BaseLoader)
    assert "ports" not in manual["services"]["fiftyone"]
    for name in ("lab", "fiftyone"):
        for key in ("MLFLOW_TRACKING_URI", "MLFLOW_PUBLIC_URL", "FIFTYONE_PUBLIC_URL"):
            assert services[name]["environment"][key].startswith("${" + key + ":?")


@pytest.mark.parametrize(
    ("config", "field"),
    [
        ("train/tracking/mlflow.yaml", "uri"),
        ("infer/inference.yaml", "tracking.uri"),
        ("eval/evaluate.yaml", "tracking.uri"),
        ("eval/compare.yaml", "tracking.uri"),
        ("export/export.yaml", "tracking_uri"),
    ],
)
def test_jobs_use_the_tracking_api_instead_of_the_public_url(monkeypatch, config, field):
    monkeypatch.setenv("MLFLOW_PUBLIC_URL", "https://example.org/mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracking.test:6000")
    job = OmegaConf.load(ROOT / "configs" / config)
    assert OmegaConf.select(job, field) == "http://tracking.test:6000"
