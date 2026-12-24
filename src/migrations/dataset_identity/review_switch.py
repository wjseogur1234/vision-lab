"""앱 정지 후 원본과 검증한 검수 DB를 같은 볼륨에서 교체하거나 되돌린다."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

from pymongo import MongoClient

STATE = Path("/state")
ACTIVE = STATE / ".fiftyone/var/lib/mongo"
BACKUP = STATE / "before-review-names"
STAGED = STATE / "after-review-names"


def verify(folder, expected):
    if not (folder / "WiredTiger").is_file():
        raise ValueError(folder)
    with subprocess.Popen([
        "/usr/local/lib/python3.11/site-packages/fiftyone/db/bin/mongod",
        "--dbpath", str(folder), "--logpath", str(STATE / "switch.log"),
        "--logappend", "--port", "28182", "--bind_ip", "127.0.0.1", "--nounixsocket",
    ]) as server:
        try:
            with MongoClient("127.0.0.1", 28182, serverSelectionTimeoutMS=15000) as client:
                actual = client.fiftyone.command("dbHash")["md5"]
                if server.poll() is not None or actual != expected:
                    raise RuntimeError(f"검수 데이터 변경 감지: {actual}")
        finally:
            server.terminate()
    if server.returncode:
        raise RuntimeError("검증 DB 종료 실패")


def switch(rollback):
    report = json.loads(Path("/work/report.json").read_text())
    source, archive = (BACKUP, STAGED) if rollback else (STAGED, BACKUP)
    if archive.exists():
        raise FileExistsError(archive)
    if not rollback:
        shutil.copytree("/work/clone", source)
    verify(source, report["before" if rollback else "after"])
    verify(ACTIVE, report["after" if rollback else "before"])
    ACTIVE.rename(archive)
    try:
        source.rename(ACTIVE)
    except OSError:
        archive.rename(ACTIVE)
        raise
    print("복원 완료" if rollback else "교체 완료")


if __name__ == "__main__":
    if sys.argv[1:] not in (["apply"], ["rollback"]):
        raise SystemExit("사용법: review_switch.py {apply|rollback}")
    switch(sys.argv[1] == "rollback")
