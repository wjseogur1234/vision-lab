from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from data.execution import bind_config
from tracking.run_inputs import checked_inputs, load_inputs
from utils.file_io import sha256_file, write_csv, write_json

ROOT = Path(__file__).resolve().parents[3]


def test_unknown_release_cannot_become_a_directory(tmp_path):
    with initialize_config_dir(config_dir=str(ROOT / "configs/eval"), version_base=None):
        cfg = compose(config_name="evaluate", overrides=["dataset=full/unknown-person/s2/v1"])
    with pytest.raises(ValueError):
        bind_config(OmegaConf.to_container(cfg, resolve=True), tmp_path)


def test_run_input_requires_both_ids_and_original_digest(tmp_path):
    path = tmp_path / "run.json"
    record = {"run_id": "run", "mlflow": {"run_id": "tracked"}}
    write_json(path, record)
    row = {
        "tracking_store": "copy",
        "run_id": "run",
        "mlflow_run_id": "tracked",
        "role": "train",
        "attempt": "0",
        "split": "train",
        "status": "verified",
        "record_sha256": sha256_file(path),
    }
    index = tmp_path / "data/registry/run-inputs.csv"
    write_csv(index, list(row), [row])
    assert checked_inputs(path, record, load_inputs(tmp_path)) == [row]
    assert not checked_inputs(path, {**record, "mlflow": {}}, load_inputs(tmp_path))
    path.write_bytes(path.read_bytes() + b" ")
    assert not checked_inputs(path, record, load_inputs(tmp_path))
    write_csv(index, list(row), [row, row])
    with pytest.raises(ValueError, match="중복"):
        load_inputs(tmp_path)
