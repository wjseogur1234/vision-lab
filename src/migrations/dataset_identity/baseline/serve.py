"""검수 브라우저 검증용 복제본을 최대 20분 동안 실행한다."""

import os
import subprocess
import sys
from pathlib import Path

from clone import clone_database


def main():
    clone_database()
    marker = Path("/state") / ("done-" + os.environ["CHECK_STAGE"])
    if marker.exists():
        raise FileExistsError(marker)
    process = subprocess.Popen([sys.executable, "/review/app.py", "--preserve-existing"])
    try:
        for _ in range(1200):
            if marker.is_file():
                return
            try:
                code = process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                continue
            raise RuntimeError(f"복제 서비스 조기 종료: {code}")
    finally:
        process.terminate()
        process.wait(timeout=45)


if __name__ == "__main__":
    main()
