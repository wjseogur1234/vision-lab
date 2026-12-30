from pathlib import Path

import pytest
from src.migrations.dataset_identity import links

from data.dataset_output import link_images


def test_direct_links_survive_removing_intermediate_alias(tmp_path, monkeypatch):
    owner = tmp_path / "owner"
    parent = tmp_path / "parent"
    child = tmp_path / "child"
    (owner / "images").mkdir(parents=True)
    parent.mkdir()
    child.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to("owner")
    (parent / "images").symlink_to("../alias/images")
    link_images(child, parent)
    direct = Path("../owner/images")
    assert (child / "images").readlink() == direct
    image = parent / "images"
    monkeypatch.setattr(links, "references", lambda _: [(image, str(direct))])
    assert links.materialize(None) == [image]
    assert image.readlink() == Path("../alias/images")
    assert links.materialize(None, apply=True) == [image]
    alias.unlink()
    assert image.samefile(child / "images")
    assert not links.materialize(None)


def test_image_link_conflict_preserves_existing_target(tmp_path, monkeypatch):
    for name in ("expected", "other"):
        (tmp_path / name).mkdir()
    image = tmp_path / "images"
    image.symlink_to("other")
    monkeypatch.setattr(links, "references", lambda _: [(image, "expected")])
    with pytest.raises(ValueError, match="대상 불일치"):
        links.materialize(None, apply=True)
    assert image.readlink() == Path("other")
