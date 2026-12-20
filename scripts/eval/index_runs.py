"""실험과 실행 목록에 현재 로그 경로를 기록한다."""

from pathlib import Path

from tracking.run_index import build_index

if __name__ == "__main__":
    index = build_index(Path("outputs/runs/detect"))
    print(index)
