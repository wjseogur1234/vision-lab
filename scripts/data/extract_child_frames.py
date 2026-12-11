"""통합 분할 안의 K를 사용해 110 MP4에서 필요한 JPG만 추출한다."""

import argparse
from pathlib import Path

from data.child_frames import extract_frames
from utils.file_io import read_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split-plan", type=Path, default=Path("configs/prep/splits/detect-person-all.splits.yaml")
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    child = read_yaml(args.split_plan)["child_zone"]
    dest = args.output_dir / child["frames_folder"]
    count = extract_frames(Path(child["source_manifest"]), args.raw_dir / child["dataset_folder"],
                           dest, child["frames_per_video"])
    print(f"{dest}: {count}장")


if __name__ == "__main__":
    main()
