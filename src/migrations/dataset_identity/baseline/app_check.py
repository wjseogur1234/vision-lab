"""복제 서비스의 시작 및 자동 탐색 전후 MongoDB 내용을 확인한다."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from clone import clone_database


def main():
    db = clone_database()
    before = db.command("dbHash")["collections"]
    old = {d["name"]: d for d in db.datasets.find()}
    process = subprocess.Popen(
        [sys.executable, "/review/app.py", "--preserve-existing"], env=os.environ.copy()
    )
    try:
        for _ in range(90):
            if process.poll() is not None:
                raise RuntimeError("검수 서비스가 종료되었습니다.")
            try:
                with urlopen("http://127.0.0.1:5151/", timeout=1) as response:
                    if response.status == 200:
                        break
            except URLError:
                time.sleep(1)
        else:
            raise TimeoutError("검수 서비스 시작 시간 초과")
        time.sleep(5)
        after = db.command("dbHash")["collections"]
        changed = [k for k in before.keys() | after.keys() if before.get(k) != after.get(k)]
        print("복제 검수 서비스 변경 컬렉션", changed)
        for doc in db.datasets.find():
            prior = old[doc["name"]]
            if prior != doc:
                print(
                    doc["name"],
                    [k for k in prior.keys() | doc.keys() if prior.get(k) != doc.get(k)],
                )
        assert not changed
        Path("/state/app-check.json").write_text(json.dumps(after))
    finally:
        process.terminate()
        process.wait(timeout=45)


if __name__ == "__main__":
    main()
