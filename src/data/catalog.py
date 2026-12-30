"""가공 데이터 게시 시 갱신하는 카탈로그와 수동 생성 진입점."""

from utils.dataset_catalog import generate, refresh_for

__all__ = ["generate", "refresh_for"]


if __name__ == "__main__":
    print(generate())
