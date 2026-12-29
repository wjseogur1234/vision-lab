"""기존 다섯 실험을 같은 ID로 유지하면서 작업 중심 이름으로 전환한다."""

import argparse

from mlflow import MlflowClient
from mlflow.entities import ViewType

from tracking.layout import experiment_name, experiment_tags
from tracking.run_archive import URI

LEGACY = (
    ("train", "detect-person-all-640", "baseline"),
    ("eval", "multisource-person-long640-filtered-s2-v1", "baseline-eval"),
    ("compare", "multisource-person-long640-filtered-s2-v1", "compare"),
    ("eval", "aihub110-person-100k-long640-filtered-s2-v1", "baseline-eval"),
    ("compare", "aihub110-person-100k-long640-filtered-s2-v1", "compare"),
)


def plan(client):
    """모든 이름과 출처를 확인한 뒤에만 변경한다. 중단 후 다시 실행할 수 있다."""
    changes = []
    for kind, dataset, suffix in LEGACY:
        old = f"{dataset}_{suffix}"
        new = experiment_name({}, kind, dataset=dataset)
        source = client.get_experiment_by_name(old)
        target = client.get_experiment_by_name(new)
        if source and target:
            raise ValueError(f"실험 이름 충돌: {old} → {new}")
        group = source or target
        if not group:
            continue
        if group.lifecycle_stage != "active" or group.tags.get("kind") != kind:
            raise ValueError(f"활성 실험의 작업 종류를 확인하세요: {group.name}")
        tags = experiment_tags(new, kind)
        if any(group.tags.get(k) not in (None, v) for k, v in tags.items()):
            raise ValueError(f"실험 데이터셋 태그 충돌: {group.name}")
        updates = {k: v for k, v in tags.items() if k not in group.tags}
        eid = group.experiment_id
        runs = []
        token = None
        while True:
            page = client.search_runs(
                [eid], run_view_type=ViewType.ACTIVE_ONLY, max_results=100, page_token=token,
            )
            for run in page:
                fields = run.data.tags
                if target and fields.get("experiment.name") == new:
                    continue
                if (run.info.status == "RUNNING" or fields.get("kind") != kind
                        or fields.get("dataset") != dataset or fields.get("experiment.name") != old):
                    raise ValueError(f"실행 출처 또는 상태 확인 필요: {run.info.run_id}")
                runs.append(run.info.run_id)
            token = page.token
            if not token:
                break
        if source or updates or runs:
            changes.append((eid, group.name, new, updates, runs))
    return changes


def migrate(client, *, apply=False):
    changes = plan(client)
    for eid, current, new, tags, runs in changes:
        print(f"ID {eid} · {current} → {new} · 실험 태그 {len(tags)}개 · Run 태그 {len(runs)}개")
        if not apply:
            continue
        if current != new:
            client.rename_experiment(eid, new)
        for key, value in tags.items():
            client.set_experiment_tag(eid, key, value)
        for mid in runs:
            client.set_tag(mid, "experiment.name", new)
    return len(changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="기본값은 미리보기")
    args = parser.parse_args()
    count = migrate(MlflowClient(tracking_uri=URI), apply=args.apply)
    print("변경" if args.apply else "예정", f"{count}개 실험")
