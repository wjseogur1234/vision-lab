from pathlib import Path
from types import SimpleNamespace

import pytest

from train import weights as weight_files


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
    weights = tmp_path / "weights" / "baseline" / "v1" / f"{name}.pt"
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


def test_baseline_save_preserves_existing_file_and_cleans_temporary_file(tmp_path):
    path = tmp_path / "model.pt"
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        weight_files.save_baseline(path, lambda filename: Path(filename).write_bytes(b"new"))
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]
