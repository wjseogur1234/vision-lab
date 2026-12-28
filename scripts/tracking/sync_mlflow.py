"""기존 MLflow 실행에 누락된 파일과 연관 실행 링크를 추가한다."""

import argparse
from pathlib import Path

from tracking.mlflow_views import browser_url, publish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/runs/detect"))
    parser.add_argument("--uri", default="http://mlflow:5000")
    parser.add_argument("--apply", action="store_true", help="기본값은 변경 예정 내역만 표시")
    parser.add_argument("--include-raw", action="store_true", help="평가의 대용량 예측·판정도 게시")
    args = parser.parse_args()
    route, counts = publish(args.root, args.uri, apply=args.apply, include_raw=args.include_raw)
    action = "적용" if args.apply else "예정"
    print(f"{action} · Run {counts['runs']}건 · 파일 {counts['files']}개 · 설명 {counts['notes']}건")
    if args.uri.startswith(("http://", "https://")) and "@" not in args.uri:
        print(f"전체 실행 {browser_url(args.uri, route)}")


if __name__ == "__main__":
    main()
