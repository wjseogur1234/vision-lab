"""격리 검수본 하나의 예전 browse-full- 이름을 복원해 중복 방지를 시험한다."""

import json
import sys
from pathlib import Path

from clone import clone_database


def main():
    db = clone_database()
    sys.path.insert(0, "/review")
    import fiftyone as fo
    from catalog import ROOT, register

    name = "person"
    legacy = "browse-full-" + name
    before = {r["name"]: str(r["_id"]) for r in db.datasets.find()}
    assert legacy not in before and name in before
    dataset = fo.load_dataset(name)
    first = dataset.first().id
    views = set(dataset.list_saved_views())
    signature = dataset.info["catalog_inputs"]
    dataset.name = legacy
    try:
        for _ in range(2):
            register(ROOT / "full" / name, name, [], signature)
        restored = fo.load_dataset(name)
        assert first == restored.first().id and views == set(restored.list_saved_views())
        assert before == {r["name"]: str(r["_id"]) for r in db.datasets.find()}
        Path("/state/catalog-check.json").write_text(
            json.dumps(
                {
                    "id": before[name],
                    "sample_id": first,
                    "views": len(views),
                    "datasets": len(before),
                }
            )
        )
    finally:
        if fo.dataset_exists(legacy) and not fo.dataset_exists(name):
            fo.load_dataset(legacy).name = name


if __name__ == "__main__":
    main()
