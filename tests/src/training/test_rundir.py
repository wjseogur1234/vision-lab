from pathlib import Path

import pytest

from training import rundir


def test_claim_reserves_names_and_increments_explicit_suffix(tmp_path: Path):
    root = tmp_path / "runs"
    assert rundir.claim(root, "baseline").name == "baseline"
    assert rundir.claim(root, "baseline").name == "baseline-v2"
    assert rundir.claim(root, "baseline-v2").name == "baseline-v3"
    assert (root / "baseline-v3").is_dir()


def test_claim_preserves_dataset_version(tmp_path: Path):
    name = "yolox-s_aihub101-ped-v2"
    assert rundir.claim(tmp_path, name, default_name=name).name == name
    assert rundir.claim(tmp_path, name, default_name=name).name == f"{name}-v2"
    assert rundir.claim(tmp_path, name, default_name=name).name == f"{name}-v3"


def test_lock_rejects_second_holder_and_releases_after_error(tmp_path: Path):
    with pytest.raises(ValueError, match="failed"), rundir.lock(tmp_path):
        with pytest.raises(rundir.RunDirBusy), rundir.lock(tmp_path):
            pytest.fail("같은 폴더의 잠금을 두 번 확보했다.")
        raise ValueError("failed")

    with rundir.lock(tmp_path):
        assert tmp_path.is_dir()


def test_run_record_round_trip_and_failed_write_preserves_previous(tmp_path: Path):
    original = {"schema_version": 1, "execution": {"started_at": rundir.utc_now()}}
    rundir.write_record(tmp_path, original)
    assert rundir.read_record(tmp_path) == original

    with pytest.raises(TypeError):
        rundir.write_record(tmp_path, {"execution": object()})

    assert rundir.read_record(tmp_path) == original
    assert list(tmp_path.iterdir()) == [tmp_path / "run.json"]
