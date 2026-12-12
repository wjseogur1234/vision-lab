"""가공 데이터셋 입력 읽기 테스트."""

from pathlib import Path

from data.dataset_input import resolve_image_root


def test_image_root_prefers_configured_folder(tmp_path: Path):
    configured = tmp_path / "ssd-images"
    configured.mkdir()
    (tmp_path / "images").mkdir()
    (tmp_path / "metadata.yaml").write_text(f"image_root: {configured}\n", encoding="utf-8")

    assert resolve_image_root(tmp_path) == configured


def test_image_root_falls_back_to_images_folder(tmp_path: Path):
    (tmp_path / "images").mkdir()
    (tmp_path / "metadata.yaml").write_text(
        f"image_root: {tmp_path / 'missing'}\n", encoding="utf-8"
    )

    assert resolve_image_root(tmp_path) == tmp_path / "images"


def test_image_root_uses_given_metadata_instead_of_file(tmp_path: Path):
    configured = tmp_path / "ssd-images"
    configured.mkdir()
    (tmp_path / "metadata.yaml").write_text(f"image_root: {configured}\n", encoding="utf-8")

    assert resolve_image_root(tmp_path, {}) == Path("data/raw")


def test_image_root_defaults_to_raw_links(tmp_path: Path):
    assert resolve_image_root(tmp_path) == Path("data/raw")
