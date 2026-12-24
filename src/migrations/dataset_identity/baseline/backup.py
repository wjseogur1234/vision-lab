"""운영 MongoDB를 읽기만 한다. 표준 출력은 보호된 BSON 파일로 저장한다."""

import os
import struct
import sys

import bson
from pymongo import MongoClient


def main():
    db = MongoClient(
        "127.0.0.1", int(os.environ["MONGO_PORT"]), serverSelectionTimeoutMS=3000
    ).fiftyone

    def send(b):
        sys.stdout.buffer.write(struct.pack(">Q", len(b)))
        sys.stdout.buffer.write(b)

    h = db.command("dbHash")["collections"]
    send(bson.encode(h))
    for c in sorted(db.list_collection_names()):
        if c.startswith("system."):
            continue
        col = db[c]
        send(
            bson.encode(
                {
                    "name": c,
                    "options": col.options(),
                    "indexes": list(col.list_indexes()),
                    "n": col.count_documents({}),
                }
            )
        )
        for b in col.find_raw_batches({}).sort("_id", 1).batch_size(1500):
            send(b)
        send(b"")
    send(b"")
    assert h == db.command("dbHash")["collections"]
    send(bson.encode(h))


if __name__ == "__main__":
    main()
