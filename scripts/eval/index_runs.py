"""검출 실행 목록과 데이터셋별 보고서를 다시 생성한다."""

from tracking.run_archive import ROOT
from tracking.run_catalog import restore
from tracking.run_index import build_index

if __name__ == "__main__":
    restore()
    index = build_index(ROOT)
    print(index)
