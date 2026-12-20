from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from train import weights as weight_files
from utils.file_io import sha256_file


@pytest.mark.parametrize(
    ("name", "published"),
    [
        ("yolox-s", "LibreYOLOXs"),
        ("yolo9-s", "LibreYOLO9s"),
        ("dfine-s", "LibreDFINEs"),
        ("rfdetr-s", "LibreRFDETRs"),
        ("yolox-m", "LibreYOLOXm"),
        ("yolo9-t", "LibreYOLO9t"),
    ],
)
def test_missing_baseline_download_uses_published_filename(tmp_path, monkeypatch, name, published):
    monkeypatch.chdir(tmp_path)
    weights = tmp_path / "weights" / f"{published}.pt"
    for folder in ("pretrained", "baseline/v1", "baseline"):
        old = tmp_path / "weights" / folder / f"{name}.pt"
        assert weight_files.resolve_weights_path(old) == weights
    downloads = []

    def download(url, path, *, verify):
        downloads.append((url, path))
        assert callable(verify)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"weights")

    if name == "rfdetr-s":
        # 가중치 다운로드에는 RF-DETR 학습 모듈이 필요 없다.
        monkeypatch.setattr(weight_files, "libreyolo", SimpleNamespace())
    monkeypatch.setattr(weight_files, "download_url_to_path", download)
    weight_files.download_missing_baseline(weights)
    weight_files.download_missing_baseline(weights)
    assert len(downloads) == 1
    url, destination = downloads[0]
    assert url.endswith(f"/{published}.pt")
    assert destination == weights


def test_download_skips_training_checkpoints_and_unknown_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def fail(*args, **kwargs):
        pytest.fail("학습 결과 경로에는 외부 가중치를 내려받지 않는다.")

    monkeypatch.setattr(weight_files, "download_url_to_path", fail)
    with pytest.raises(FileNotFoundError, match="공식 배포"):
        weight_files.resolve_weights_path(Path("weights/baseline/v1/yolo9_p2-s.pt"))
    for name in (
        "run/weights/LibreYOLO9s.pt", "weights/last.pt", "weights/finetuned-50ep/yolo9-s.pt"
    ):
        weight_files.download_missing_baseline(Path(name))


def test_old_finetuned_path_uses_only_an_unambiguous_verified_snapshot(tmp_path):
    old = tmp_path / "weights/finetuned-50ep/yolo9-s.pt"
    legacy = tmp_path / "weights/baseline/v2/yolo9-s.pt"
    with pytest.raises(FileNotFoundError, match="종료본"):
        weight_files.resolve_weights_path(old)
    root = tmp_path / "outputs/runs/detect"
    last = root / "a/weights/last-epoch-0050.pt"
    last.parent.mkdir(parents=True)
    last.write_bytes(b"epoch 50")
    meta = {
        "architecture": "yolo9-s",
        "role": "finetuned",
        "source": {"sha256": sha256_file(last)},
    }
    pointer = last.with_suffix(".pt.dvc")
    pointer.write_text(yaml.safe_dump({"meta": meta}))
    assert weight_files.resolve_weights_path(old) == last
    assert weight_files.resolve_weights_path(legacy) == last
    last.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="해시"):
        weight_files.resolve_weights_path(old)
    other = root / "b/weights" / pointer.name
    other.parent.mkdir(parents=True)
    other.write_bytes(pointer.read_bytes())
    with pytest.raises(ValueError, match="여러 개"):
        weight_files.resolve_weights_path(old)
    old.parent.mkdir(parents=True)
    old.write_bytes(b"local")
    assert weight_files.resolve_weights_path(old) == old


def test_native_weights_and_pre_migration_paths(tmp_path):
    folder = tmp_path / "weights"
    folder.mkdir()
    (tmp_path / ".hydra").mkdir()
    (folder / "epoch_10.pt").write_bytes(b"epoch ten")
    weight_files.archive_checkpoint(tmp_path, 10)
    saved = folder / "epoch-0010.pt"
    assert saved.read_bytes() == b"epoch ten"
    assert weight_files.resolve_weights_path(tmp_path / "checkpoints" / saved.name) == saved
    assert not (tmp_path / "checkpoints").exists()
    (folder / "epoch_10.pt").write_bytes(b"another")
    with pytest.raises(FileExistsError):
        weight_files.archive_checkpoint(tmp_path, 10)
    assert saved.read_bytes() == b"epoch ten"


def test_baseline_save_preserves_existing_file_and_cleans_temporary_file(tmp_path):
    path = tmp_path / "model.pt"
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        weight_files.save_baseline(path, lambda filename: Path(filename).write_bytes(b"new"))
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]
