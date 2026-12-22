"""검출 실행 목록과 데이터셋별 보고서를 다시 생성한다."""

from pathlib import Path

from tracking.run_index import build_index

if __name__ == "__main__":
    index = build_index(Path("outputs/runs/detect"))
    print(index)
