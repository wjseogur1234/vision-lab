"""빈 검수 복제본에만 백업한 컬렉션과 인덱스를 복원한다."""

import hashlib
import json
import struct
from pathlib import Path as P

import bson
from bson.raw_bson import RawBSONDocument
from clone import clone_database


def main():
    db = clone_database()
    if db.list_collection_names():
        raise RuntimeError("비어 있는 복제 공간이 필요합니다.")

    def take():
        n = struct.unpack(">Q", f.read(8))[0]
        b = f.read(n)
        assert len(b) == n
        return b

    with open("/state/backup.bson", "rb") as f:
        start = bson.decode(take())
        report = {}
        while chunk := take():
            spec = bson.decode(chunk)
            name = spec["name"]
            col = db.create_collection(name, **spec["options"])
            h = hashlib.sha256()
            while batch := take():
                h.update(batch)
                docs = []
                i = 0
                while i < len(batch):
                    length = struct.unpack_from("<i", batch, i)[0]
                    docs.append(RawBSONDocument(batch[i : i + length]))
                    i += length
                col.insert_many(docs)
            for specidx in spec["indexes"]:
                if specidx["name"] == "_id_":
                    continue
                keys = list(specidx.pop("key").items())
                specidx.pop("v", None)
                col.create_index(keys, **specidx)
            assert col.count_documents({}) == spec["n"]
            other = hashlib.sha256()
            for b in col.find_raw_batches({}).sort("_id", 1):
                other.update(b)
            assert other.digest() == h.digest(), name
            report[name] = {
                "count": spec["n"],
                "sha256": h.hexdigest(),
                "indexes": len(spec["indexes"]),
            }
            print(name, spec["n"], flush=True)
        assert bson.decode(take()) == start and not f.read()
        P("/state/restore.json").write_text(
            json.dumps({"original": start, "restored": report}, indent=2)
        )

    import fiftyone as fo

    ds = fo.load_dataset("detect-person-110-100k-640-2split-v3")
    print(len(ds), ds.list_saved_views(), ds.list_evaluations(), ds.first().id)


if __name__ == "__main__":
    main()
