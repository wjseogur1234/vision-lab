"""운영 볼륨을 덮는 전용 작업 폴더에서만 복제 MongoDB를 연다."""

import atexit
import os
import subprocess
from pathlib import Path

from pymongo import MongoClient


def clone_database():
    snapshot = Path("/state/names-report.json").is_file() and Path("/state/clone/WiredTiger").is_file()
    if Path("/state/.fiftyone/var/lib/mongo").exists() or not (
        Path("/state/backup.bson").is_file() or snapshot
    ):
        raise RuntimeError("검수 복제용 마운트가 아닙니다.")
    folder = Path("/state/clone")
    folder.mkdir(exist_ok=True)
    server = subprocess.Popen(
        [
            "/usr/local/lib/python3.11/site-packages/fiftyone/db/bin/mongod",
            "--dbpath",
            str(folder),
            "--logpath",
            "/state/clone.log",
            "--port",
            "28181",
            "--bind_ip",
            "127.0.0.1",
            "--nounixsocket",
        ]
    )

    @atexit.register
    def stop():
        server.terminate()
        server.wait(timeout=45)

    uri = "mongodb://127.0.0.1:28181"
    os.environ["FIFTYONE_DATABASE_URI"] = uri
    client = MongoClient(uri)
    client.admin.command("ping")
    if server.poll() is not None:
        raise RuntimeError("복제 MongoDB를 시작하지 못했습니다.")
    return client.fiftyone
