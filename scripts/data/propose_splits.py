import logging
from pathlib import Path

import hydra
import yaml

from scripts._common import CONFIG_PATH, setup_logging, to_args
from data.split_locations import (
    group_summary,
    location_stats,
    propose,
    propose_capture_groups,
    write_split_plan,
)

logger = logging.getLogger(__name__)


def capture_plan(child, ratios, seed):
    groups, summary = propose_capture_groups(
        Path(child["source_manifest"]), child["frames_per_video"], ratios, f"110:{seed}",
    )
    for split, counts in summary.items():
        logger.info("110 %s: %s", split, counts)
    return {**child, "unit": "capture_minute", "splits": groups, "summary": summary}


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="propose_splits")
def main(cfg):
    args = to_args(cfg, paths=("manifest", "output"))
    setup_logging(args.log_level, args.log_levels)
    split_names = list(args.ratios)
    ratios = list(args.ratios.values())
    child_zone = getattr(args, "child_zone", None)
    if getattr(args, "reuse_locations", False):
        plan = yaml.safe_load(args.output.read_text(encoding="utf-8"))
        if (not child_zone or plan["source_manifest"] != args.manifest.as_posix()
                or plan["ratios"] != args.ratios or plan["seed"] != args.seed):
            raise ValueError("기존 101 분할 안과 요청 조건이 다릅니다.")
        plan["child_zone"] = capture_plan(child_zone, args.ratios, args.seed)
        write_split_plan(args.output, plan)
        return

    stats = location_stats(args.manifest)
    logger.info("manifest: %s (장소 %d곳)", args.manifest, len(stats))
    # 통합 분할은 기준 seed에서 출처별 난수열을 만든다.
    location_seed = f"101:{args.seed}" if child_zone else args.seed
    groups = propose(
        stats, ratios, location_seed, args.trials, args.min_locations, args.min_person_images,
        args.required_kinds, args.required_heights,
    )
    plan = {
        "source_manifest": args.manifest.as_posix(),
        "unit": "location",
        "ratios": args.ratios,
        "seed": args.seed,
        "min_locations": args.min_locations,
        "min_person_images": args.min_person_images,
        "splits": dict(zip(split_names, groups)),
    }
    if child_zone:
        plan.update(
            required_kinds=args.required_kinds, required_heights=args.required_heights,
            trials=args.trials,
        )
        plan["summary"] = {}
        for split, group in plan["splits"].items():
            summary = group_summary(stats, group)
            summary["background_images"] = summary["images"] - summary["person_images"]
            plan["summary"][split] = summary
        plan["child_zone"] = capture_plan(child_zone, args.ratios, args.seed)
    write_split_plan(args.output, plan)
    total = sum(item["person_images"] for item in stats.values())
    for split, group in zip(split_names, groups):
        summary = group_summary(stats, group)
        logger.info(
            "%s: 장소 %d, 이미지 %d, 보행자 이미지 %d (%.1f%%), 카메라 %s, 높이 %s",
            split, summary["locations"], summary["images"], summary["person_images"],
            summary["person_images"] / total * 100, summary["kinds"], summary["heights"],
        )
    logger.info("분할 안 저장: %s", args.output)


if __name__ == "__main__":
    main()
