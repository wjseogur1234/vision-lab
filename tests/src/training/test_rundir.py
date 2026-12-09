from pathlib import Path

import pytest

from training import rundir


def test_claim_allocates_numbered_directories(tmp_path):
    for expected in ["run-001", "run-002", "run-003"]:
        path = rundir.claim(tmp_path, None)
        assert path.name == expected
        assert path.is_dir()


@pytest.mark.parametrize(("last", "expected"), [("run-005", "run-006"), ("run-999", "run-1000")])
def test_claim_uses_largest_directory_number(tmp_path, last, expected):
    for name in ["run-001", last, "baseline_90", "yolox-s_aihub101-ped-v2"]:
        (tmp_path / name).mkdir()
    assert rundir.claim(tmp_path, None).name == expected


def test_claim_increments_custom_name(tmp_path):
    for expected in ["baseline", "baseline_2", "baseline_3"]:
        assert rundir.claim(tmp_path, "baseline").name == expected


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "/path", "a\\b"])
def test_claim_rejects_invalid_names(tmp_path, name):
    with pytest.raises(ValueError):
        rundir.claim(tmp_path, name)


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
