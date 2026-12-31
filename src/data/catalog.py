"""가공 데이터 게시 시 갱신하는 카탈로그와 수동 생성 진입점."""

import json
import sys

from utils.dataset_catalog import generate, refresh_for

__all__ = ["generate", "refresh_for"]


if __name__ == "__main__":
    usage = "python -m data.catalog [--fiftyone-val]"
    match sys.argv[1:]:
        case []:
            print(generate())
        case ["--fiftyone-val"]:
            try:
                entries = json.load(sys.stdin)
            except json.JSONDecodeError as exc:
                raise SystemExit("FiftyOne 등록 목록 JSON을 읽을 수 없습니다") from exc
            if not isinstance(entries, dict):
                raise SystemExit("FiftyOne 등록 목록 형식이 잘못되었습니다")
            print(generate(validation=entries))
        case ["-h" | "--help"]:
            print(usage)
            print("--fiftyone-val  수동 검수 앱의 val 등록 목록을 표준 입력에서 읽는다")
        case _:
            raise SystemExit(usage)
