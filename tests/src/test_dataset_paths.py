from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from utils.dataset_paths import dataset_path, recorded_path

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name,scope", [
    ("person-2split", "raw"),
    ("detect-person-110-100k-640-2split-v3", "raw"),
    ("person-mini-2split", "smoke"),
    ("detect-person-all-mini", "smoke"),
])
def test_paths_and_previous_records(tmp_path, name, scope):
    expected = Path("data/processed") / scope / name
    assert dataset_path(name) == expected
    if scope == "raw":
        assert dataset_path(name, "full") == expected
        legacy = Path("data/processed/full") / name
        assert recorded_path(legacy, tmp_path) == tmp_path / expected
    for prefix in (Path("."), Path("/app"), tmp_path):
        old = prefix / "data/processed" / name
        assert recorded_path(old, tmp_path) == tmp_path / expected
        assert recorded_path(prefix / expected, tmp_path) == tmp_path / expected
        assert recorded_path(old / "annotations/val.json", tmp_path) == (
            tmp_path / expected / "annotations/val.json"
        )
    assert recorded_path(f"data/processed/{name}.dvc", tmp_path) == (
        tmp_path / expected.with_suffix(".dvc")
    )


def test_scope_and_custom_paths(tmp_path):
    assert dataset_path("test-set", "smoke") == Path("data/processed/smoke/test-set")
    assert recorded_path("data/processed/metadata/person-mini/images.csv", tmp_path) == (
        tmp_path / "data/processed/smoke/metadata/person-mini/images.csv"
    )
    assert recorded_path(tmp_path / "other", ROOT) == tmp_path / "other"
    with pytest.raises(ValueError):
        dataset_path("../outside")
    with pytest.raises(ValueError):
        dataset_path("person", "../outside")


def test_mlflow_input_resolves_without_link_at_processed_root(tmp_path):
    dataset = "detect-person-all-640"
    expected = tmp_path / "data/processed/raw" / dataset
    expected.mkdir(parents=True)
    for ref in (f"file:///app/data/processed/{dataset}", expected.as_uri(), f"data/processed/{dataset}"):
        assert recorded_path(ref, tmp_path).samefile(expected)
    assert not (tmp_path / "data/processed" / dataset).exists()
    with pytest.raises(ValueError):
        recorded_path("file://another-host/app/data/processed/demo", tmp_path)


@pytest.mark.parametrize("scope", ["raw", "smoke"])
def test_evaluation_and_preparation_agree(scope):
    args = [f"dataset_scope={scope}", "dataset=sample"]
    with initialize_config_dir(config_dir=str(ROOT / "configs/eval"), version_base=None):
        evaluation = compose(config_name="evaluate", overrides=args)
    with initialize_config_dir(config_dir=str(ROOT / "configs/prep"), version_base=None):
        metadata = compose(config_name="build_metadata", overrides=args)
        validation = compose(config_name="validate_dataset", overrides=args)
    root = f"data/processed/{scope}"
    assert metadata.dataset_dir == validation.dataset_dir == evaluation.dataset_dir == f"{root}/sample"
    assert metadata.output_dir == evaluation.metadata_dir == f"{root}/metadata/sample"
