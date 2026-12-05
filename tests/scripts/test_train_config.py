from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir


@pytest.mark.parametrize(
    ("overrides", "project"),
    [
        ([], "outputs/runs/detect"),
        (["project=outputs/custom"], "outputs/custom"),
    ],
)
def test_training_output_defaults(monkeypatch, overrides, project):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)

    with initialize_config_dir(config_dir=str(root / "configs/train"), version_base=None):
        config = compose(config_name="train", overrides=overrides, return_hydra_config=True)

    assert config.task == "detect"
    assert config.project == project
    assert config.resume is None
    assert config.name == f"{config.model.id}_{config.data}"
    assert config.hydra.sweep.dir.startswith("outputs/sweeps/")
    assert config.hydra.sweep.subdir == ""
