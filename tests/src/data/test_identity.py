import hashlib
import json
import shutil
from dataclasses import replace

import pytest
from PIL import Image
from src.migrations.dataset_identity.links import materialize
from src.migrations.dataset_identity.physical import rollback, transaction, tree

from data.execution import bind_config, bind_training, evaluation_input
from data.fingerprint import fingerprint, frame_fingerprint, sample_id
from data.identity import Identity, build_id
from data.registry import REGISTRY, Registry, select_dataset
from data.release import publish_release
from eval.comparison import check_comparable
from tracking.provenance import dataset_hash_source
from utils.dataset_paths import dataset_path
from utils.file_io import read_csv, read_yaml, sha256_file, write_csv, write_json, write_yaml


def test_name_and_release_are_structured(tmp_path):
    basic = Identity("full", "aihub101", "person", 1)
    assert basic.canonical_name == "aihub101-person-v1"
    assert basic.release_key == "full/aihub101-person/default/v1"
    spec = Identity("full", "aihub110", "person", 1, "100k", "long640", "reviewed", "s2-location")
    assert spec.canonical_name == "aihub110-person-100k-long640-reviewed-s2-location-v1"
    assert spec.release_key == "full/aihub110-person/100k-long640-reviewed-s2-location/v1"
    assert build_id() != build_id()
    folder, config = spec.destinations(tmp_path)
    config.parent.mkdir(parents=True)
    config.touch()
    with pytest.raises(FileExistsError):
        spec.destinations(tmp_path)
    folder.parent.mkdir(parents=True)
    folder.symlink_to("missing")
    with pytest.raises(FileExistsError):
        spec.destinations(tmp_path)
    for field, value in [
        ("release", True),
        ("release", 0),
        ("profile", "../"),
        ("source", "bad--id"),
        ("target", "latest"),
        ("variant", "final"),
        ("resolution", "640"),
        ("split_tag", "2split"),
    ]:
        with pytest.raises(ValueError):
            replace(spec, **{field: value})


@pytest.fixture
def export(tmp_path):
    path = dataset_path("old-2split")
    folder = tmp_path / path
    (folder / "images").mkdir(parents=True)
    write_yaml(
        folder / "metadata.yaml",
        {
            "name": folder.name,
            "image_root": str(folder / "images"),
            "summary": {"train": {}, "val": {}},
            "parent_dataset": "old",
        },
    )
    rows = []
    for i, split in enumerate(["train", "val"]):
        images = []
        for j in range(2):
            name = f"{split}-{j}.png"
            Image.new("RGB", (4, 3), color=10 * i + j).save(folder / "images" / name)
            rows.append(
                {"file_name": name, "split": split, "sample_id": f"사진-{i}{j}", "location": split}
            )
            images.append({"id": j, "file_name": name, "width": 4, "height": 3})
        write_json(
            folder / f"annotations/{split}.json",
            {
                "images": images,
                "categories": [{"id": 1, "name": "person"}],
                "annotations": [{"id": 1, "image_id": 0, "category_id": 1, "bbox": [1, 1, 2, 1]}],
            },
        )
    write_csv(folder / "manifest.csv", list(rows[0]), rows)
    return folder


def test_full_and_subset_hashes(export):
    def h(rows):
        return hashlib.sha256(
            json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()

    report = fingerprint(export, group_by="location")
    assert report == fingerprint(export, group_by="location")
    splits = ("train", "val")
    images = h(
        [
            [f"사진-{i}{j}", sha256_file(export / f"images/{s}-{j}.png")]
            for i, s in enumerate(splits)
            for j in range(2)
        ]
    )
    annotations = h(
        [[f"annotations/{s}.json", sha256_file(export / f"annotations/{s}.json")] for s in splits]
    )
    assignments = h([[f"사진-{i}{j}", s] for i, s in enumerate(splits) for j in range(2)])
    assert report["fingerprints"]["dataset"] == h(
        ["vision-lab-v1", images, annotations, assignments]
    )
    part = fingerprint(export, split="val", image_ids=[1])["parts"]["val"]
    assert part["input"] != report["parts"]["val"]["input"]
    mapped = fingerprint(export, split="val", image_ids=[1], class_map={0: 1})
    assert mapped["parts"]["val"]["input"] != part["input"]
    with pytest.raises(ValueError):
        fingerprint(export, split="val", image_ids=[3])
    path = export / "annotations/val.json"
    doc = json.loads(path.read_bytes())
    doc["annotations"][0]["bbox"][0] = 0
    write_json(path, doc)
    assert fingerprint(export, split="val", image_ids=[1])["parts"]["val"] == part
    assert fingerprint(export)["fingerprints"] != report["fingerprints"]
    row = {
        "media_type": "video_frame",
        "source": "110",
        "source_clip": "clip.mp4",
        "mp4_index": "0",
    }
    assert sample_id(row) == sample_id(dict(row, file_name="renamed"))


def test_frame_store_uses_video_and_frame_number(tmp_path):
    folder = tmp_path / "raw-frames"
    folder.mkdir()
    Image.new("RGB", (3, 4)).save(folder / "one.png")
    manifest = tmp_path / "manifest.csv"
    row = {
        "file_name": "raw-frames/one.png",
        "media_type": "video_frame",
        "source": "110",
        "source_clip": "clip.mp4",
        "mp4_index": "0",
        "width": 3,
        "height": 4,
    }
    write_csv(manifest, list(row), [row])
    original = frame_fingerprint(folder, manifest, "raw-frames")
    renamed = folder.rename(tmp_path / "aihub110-frames-v1")
    assert original == frame_fingerprint(renamed, manifest, "raw-frames")
    assert original["frames"] == 1 and original["parts"] == {}
    write_csv(manifest, list(row), [dict(row, mp4_index="10")])
    changed = frame_fingerprint(renamed, manifest, "raw-frames")
    assert changed["fingerprints"] != original["fingerprints"]
    (renamed / "unknown").touch()
    with pytest.raises(ValueError):
        frame_fingerprint(renamed, manifest, "raw-frames")


@pytest.mark.parametrize("reason", ["image", "group", "id", "category", "link", "missing", "size"])
def test_reject_bad_input(export, reason):
    label = export / "annotations/val.json"
    manifest = export / "manifest.csv"
    image = export / "images/val-0.png"
    if reason == "image":
        image.write_bytes((export / "images/train-0.png").read_bytes())
    if reason == "group":
        manifest.write_text(manifest.read_text().replace(",val\n", ",train\n"))
    if reason == "id":
        manifest.write_text(manifest.read_text().replace("사진-10", "사진-00"))
    if reason == "category":
        doc = json.loads(label.read_bytes())
        doc["annotations"][0]["category_id"] = 7
        write_json(label, doc)
    if reason == "link":
        image.unlink()
        image.symlink_to("missing")
    if reason == "missing":
        label.unlink()
    if reason == "size":
        Image.new("RGB", (3, 4)).save(image)
    with pytest.raises((ValueError, FileNotFoundError)):
        fingerprint(export, group_by="location")


@pytest.mark.parametrize("tag", ["s2", "s2-location"])
def test_compatibility_and_provenance(export, tag):
    before = dataset_hash_source(export)
    new = export.rename(export.with_name(f"aihub101-person-{tag}-v1"))
    assert dataset_hash_source(new)[0] == "unknown"
    write_yaml(new / "release.yaml", {"shared_images": True})
    assert dataset_hash_source(new) == before
    assert before[1] == "train-val-manifest"
    pointer = new.with_suffix(".dvc")
    write_yaml(pointer, {"outs": [{"md5": "b" * 32 + ".dir"}]})
    assert dataset_hash_source(new) == ("b" * 12, "dvc-md5")
    pointer.write_text("outs: [")
    assert dataset_hash_source(new) == ("unknown", "invalid-pointer")
    pointer.unlink()
    (new / "manifest.csv").unlink()
    assert dataset_hash_source(new) == ("unknown", "missing-input")


@pytest.fixture
def release(export, tmp_path):
    fp = fingerprint(export)
    spec = Identity("full", "aihub101", "person", 1, split_tag="s2")
    row = dict(
        **spec.fields(),
        uid="ds-000001",
        path=str(export.relative_to(tmp_path)),
        aliases=[export.name, "previous"],
        status="verified",
        evidence_ref="backup",
        dataset_digest=fp["fingerprints"]["dataset"],
        manifest_sha256=fp["manifest_sha256"],
        split_digests={s: r["dataset"] for s, r in fp["parts"].items()},
        metadata_sha256=sha256_file(export / "metadata.yaml"),
    )
    write_yaml(tmp_path / REGISTRY, {"schema_version": 1, "releases": [row]})
    return row


def test_aliases_and_content_conflict(export, release, tmp_path):
    for key in ("uid", "release_key", "canonical_name"):
        selected = select_dataset(release[key], repo=tmp_path, folder=export)
        assert selected.folder == export and selected.row == release
    assert selected == select_dataset("previous", repo=tmp_path)
    selected.verify()
    before = dataset_hash_source(export)
    Image.new("RGB", (4, 3), color=123).save(export / "images/train-0.png")
    assert before == dataset_hash_source(export)
    with pytest.raises(ValueError, match="콘텐츠"):
        selected.verify()
    with pytest.raises(ValueError):
        select_dataset("previous", repo=tmp_path, uid="ds-other")
    with pytest.raises(ValueError):
        select_dataset("previous", repo=tmp_path, profile="smoke")
    with pytest.raises(ValueError):
        select_dataset("previous", repo=tmp_path, folder=tmp_path)
    with pytest.raises(ValueError):
        Registry([release, dict(release, uid="ds-other")], tmp_path)
    with pytest.raises(ValueError):
        Registry([dict(release, dataset_digest="unknown")], tmp_path)
    other = dict(release, status="unverified", uid="ds-002", dataset_digest=None)
    registry = Registry([release, other], tmp_path)
    with pytest.raises(ValueError):
        registry.lookup("previous")
    with pytest.raises(ValueError):
        registry.lookup("ds-002")
    assert registry.lookup("previous", dataset_digest=release["dataset_digest"]) == release


def test_historical_pointer_and_revision_must_belong_together(release, tmp_path):
    row = {
        **release,
        "pointer_commit": "current",
        "dvc_pointer": "new.dvc",
        "original_pointer_commit": "prior",
        "original_pointer": "old.dvc",
    }
    registry = Registry([row], tmp_path)
    assert registry.lookup("previous", pointer_commit="prior", dvc_pointer="old.dvc") == row
    assert registry.lookup(row["uid"], pointer_commit="current", dvc_pointer="new.dvc") == row
    with pytest.raises(ValueError):
        registry.lookup("previous", pointer_commit="prior", dvc_pointer="new.dvc")


def test_merged_alias_preserves_review_id_and_historical_pointer(export, release, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    old = export.with_name("previous")
    folder = export.rename(export.with_name(release["canonical_name"]))
    current_pointer = folder.with_suffix(".dvc")
    previous_pointer = old.with_suffix(".dvc")
    for ptr, value in ((current_pointer, "a"), (previous_pointer, "b")):
        write_yaml(ptr, {"outs": [{"path": ptr.stem, "md5": value * 32 + ".dir"}]})
    release.update(
        path=str(folder.relative_to(tmp_path)),
        dvc_pointer=str(current_pointer.relative_to(tmp_path)),
        pointer_md5="a" * 32 + ".dir",
        pointer_sha256=sha256_file(current_pointer),
        pointer_commit="current",
        fiftyone={"name": export.name, "registration_id": "primary-id"},
        alias_history={"previous": {
            "path": str(old.relative_to(tmp_path)),
            "dataset_digest": release["dataset_digest"],
            "manifest_sha256": release["manifest_sha256"],
            "metadata_sha256": "c" * 64,
            "dvc_pointer": str(previous_pointer.relative_to(tmp_path)),
            "pointer_commit": "prior",
            "fiftyone": {"name": "previous", "registration_id": "old-id"},
        }},
    )
    registry = Registry([release], tmp_path)
    with pytest.raises(ValueError, match="호환 링크"):
        registry.resolve(old.name)
    materialize(registry, apply=True)
    assert old.samefile(folder) and export.samefile(folder)
    selected = registry.resolve(
        old.name, pointer_commit="prior", dvc_pointer=str(previous_pointer.relative_to(tmp_path))
    )
    assert selected.folder == folder
    assert selected.row["fiftyone"]["registration_id"] == "old-id"
    assert registry.resolve(release["uid"]).row["fiftyone"]["registration_id"] == "primary-id"
    history = release["alias_history"]["previous"]["fiftyone"]
    history.update(previous_name="previous", name=folder.name + "-history-person")
    assert Registry([release], tmp_path).resolve("previous").row["fiftyone"] == history
    history["previous_name"] = "unrelated"
    with pytest.raises(ValueError, match="출처 불일치"):
        Registry([release], tmp_path)
    history["previous_name"] = "previous"
    assert dataset_hash_source(old) == dataset_hash_source(folder) == ("a" * 12, "dvc-md5")
    assert read_yaml(previous_pointer)["outs"][0]["md5"] == "b" * 32 + ".dir"
    with pytest.raises(ValueError):
        registry.lookup(old.name, pointer_commit="current", dvc_pointer=str(previous_pointer.relative_to(tmp_path)))


def test_input_binding_and_comparison(tmp_path, monkeypatch, export, release):
    monkeypatch.chdir(tmp_path)
    release["split_id"] = "fixture-v1"
    write_yaml(tmp_path / REGISTRY, {"schema_version": 1, "releases": [release]})
    write_yaml(
        tmp_path / "configs/data/old-2split.yaml",
        {
            "path": str(export),
            "train": str(export / "images"),
            "val": str(export / "images"),
            "annotations": {"train": "annotations/train.json", "val": "annotations/val.json"},
            "names": {0: "person"},
        },
    )
    cfg = {"data": release["uid"], "data_config_dir": "configs/data"}
    resolved = bind_training(cfg, tmp_path)
    assert resolved["data"] == export.name
    assert set(resolved["dataset_inputs"]) == {"train", "validation"}
    assert bind_training(resolved, tmp_path, resolved) == resolved
    with pytest.raises(ValueError):
        bind_training(cfg, tmp_path, {"dataset_inputs": {}})
    key = release["release_key"]
    cfg = {"dataset": key, "dataset_dir": f"data/processed/full/{key}"}
    assert bind_config(cfg, tmp_path)["dataset_dir"] == release["path"]
    with pytest.raises(ValueError):
        bind_config({**cfg, "dataset_dir": "other"}, tmp_path)
    full = evaluation_input(export, tmp_path, "val", {0: 1})["evaluation"]
    partial = evaluation_input(export, tmp_path, "val", {0: 1}, 1)["evaluation"]
    assert full["input_digest"] != partial["input_digest"]
    assert full["images"] == 2 and partial["images"] == 1
    a = {"conditions": {"dataset": export.name, "dataset_hash": "0123456789ab"}}
    b = {"conditions": {**a["conditions"], "dataset": key}}
    check_comparable(a, b)
    assert a["conditions"]["dataset"] == export.name and b["conditions"]["dataset"] == key
    bad = {"conditions": {"dataset": export.name, "dataset_hash": "unknown"}}
    with pytest.raises(ValueError):
        check_comparable(bad, bad)


def test_new_release_is_published_only_after_validation(tmp_path, monkeypatch, export):
    monkeypatch.chdir(tmp_path)
    spec = Identity("smoke", "aihub101", "person", 1, variant="mini", split_tag="s2")
    output, configs = tmp_path / "data/processed/smoke", tmp_path / "configs/data"
    folder, config = spec.destinations(tmp_path)

    def builder(staged):
        shutil.copytree(export, staged)

    publish_release(spec, output, configs, builder)
    release = read_yaml(folder / "release.yaml")
    assert release["release_key"] == spec.release_key
    assert release["fingerprints"] == fingerprint(folder)["fingerprints"]
    assert read_yaml(config)["path"] == str(folder)
    assert all(len(r["image_sha256"]) == 64 for r in read_csv(folder / "manifest.csv"))
    with pytest.raises(FileExistsError):
        publish_release(spec, output, configs, builder)
    bad = replace(spec, split_tag="s3")
    with pytest.raises(ValueError, match="분할"):
        publish_release(bad, output, configs, builder)
    assert not any(p.exists() for p in bad.destinations(tmp_path))


def test_physical_commit_recovery_and_legacy_links(tmp_path, monkeypatch, export, release):
    monkeypatch.chdir(tmp_path)
    old = export.relative_to(tmp_path)
    new = old.with_name(release["canonical_name"])
    write_yaml(old / "release.yaml", {"shared_images": True})
    write_yaml(
        tmp_path / "configs/data" / f"{old.name}.yaml",
        {
            "path": f"/app/{old}",
            "train": f"/app/{old}/images",
            "val": f"/app/{old}/images",
            "annotations": {"train": "annotations/train.json", "val": "annotations/val.json"},
            "names": {0: "person"},
        },
    )
    release["fingerprints"] = fingerprint(export)["fingerprints"]
    release["dataset_hash"], release["hash_source"] = dataset_hash_source(old)
    release["dvc_pointer"] = None
    write_yaml(REGISTRY, {"schema_version": 1, "releases": [release]})
    (tmp_path / ".dvcignore").write_text("# previous\n")
    write_json(tmp_path / "outputs/inventory/trees" / f"{old.name}.json", {"tree": tree(old)})
    source_meta = old.parent / "metadata" / old.name
    source_meta.mkdir(parents=True)
    row = {
        "uid": release["uid"],
        "old_path": str(old),
        "new_path": str(new),
        "old_fingerprint": release["dataset_digest"],
        "validation_status": "verified",
    }
    inode = old.stat().st_ino
    previous = REGISTRY.read_bytes()
    with pytest.raises(ValueError, match="롤백 시험"):
        transaction(row, tmp_path / "failed", checked={}, simulate_failure=True, rehearsal=True)
    assert old.stat().st_ino == inode and not new.exists()
    assert previous == REGISTRY.read_bytes()
    store = tmp_path / "success"
    transaction(row, store, checked={}, rehearsal=True)
    assert new.stat().st_ino == inode and not new.is_symlink()
    assert old.is_symlink() and old.samefile(new)
    assert (source_meta.parent / new.name).samefile(source_meta)
    old.unlink()
    assert materialize(Registry.load()) == [old]
    assert materialize(Registry.load(), apply=True) == [old]
    assert materialize(Registry.load(), apply=True) == []
    rollback(store)
    assert previous == REGISTRY.read_bytes()
    assert not old.is_symlink() and old.stat().st_ino == inode and not new.exists()
    assert fingerprint(old)["fingerprints"] == release["fingerprints"]
