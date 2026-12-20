"""기존 실행을 수정하지 않고 검출 실행 목록과 로그 바로가기를 갱신한다."""

from pathlib import Path

from tracking.run_index import build_index

if __name__ == "__main__":
    index = build_index(Path("outputs/runs/detect"))
    print(index)
