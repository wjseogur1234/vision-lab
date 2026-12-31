"""실행 UUID로 학습, 평가, 비교를 연결하는 Markdown 색인."""

from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

from tracking import layout
from tracking.run_identity import public_url


def _text(value):
    text = escape(" ".join(str(value or "—").split()), quote=False)
    return text.replace("|", "&#124;").replace("[", "&#91;").replace("]", "&#93;")


def _links(root, row):
    record = Path(row["record"])
    folder = record.parent
    if folder.name == "metadata":
        folder = folder.parent
    prefix = f"../{root.parent.name}/detect/"
    links = [f"[{_text(row['run_name'])}]({prefix}{quote(record.as_posix())})"]
    if row.get("mlflow_url"):
        links.append(f"[MLflow]({row['mlflow_url']})")
    run = root / folder
    results = layout.evaluation(run)
    for label, path in (
        ("로그", run / "log.txt"),
        ("설정", layout.configuration(run) / "config.yaml"),
        ("학습 지표", run / "progress.json"),
        ("지표", results / "metrics.json"),
        ("이미지별", results / "per_image.csv"),
        ("변화", results / "comparison.csv"),
    ):
        if path.is_file():
            links.append(f"[{label}]({prefix}{quote(path.relative_to(root).as_posix())})")
    return " · ".join(links)


def render_runs(root: Path, entries: list[dict]) -> list[str]:
    """모든 실행을 한 행씩 표시한다. 이름을 바꿔도 MLflow 링크는 ID를 따른다."""
    review = public_url("FIFTYONE_PUBLIC_URL", 5151)
    lines = [
        "", "## 실행별 위치", "",
        "시각은 로컬 실행 기록을, 모델명은 MLflow 실행을 엽니다.",
        (f"[FiftyOne]({review})의 Saved Views에서 검색어를 찾으세요. "
         "검색어는 검수 후보에 표시되며 가져오기 여부는 앱에서 확인합니다."), "",
        "| 시각 · run.json | 종류 | 모델 · MLflow | 데이터셋 / 분할 | 상태 | FiftyOne 검색어 |",
        "|---|---|---|---|---|---|",
    ]
    for row in reversed(entries):
        stamp = _text(row["run_name"])
        path = f"../{root.parent.name}/detect/{quote(row['record'])}"
        model = _text(row["model"])
        if url := row.get("mlflow_url"):
            title = (row.get("mlflow_run_name") or "").removeprefix(stamp + " ")
            label = _text(title or row["model"] or "MLflow")
            model = f"[{label}]({url})"
        lines.append(
            f"| [{stamp}]({path}) | {_text(row['kind'])} | {model} | "
            f"{_text(row['dataset'])} / {_text(row['splits'])} | {_text(row['status'])} | "
            f"{_text(row.get('fiftyone_search'))} |"
        )
    return lines


def render_lineage(root: Path, entries: list[dict]) -> str:
    rows = [r for r in entries if r["kind"] in ("train", "eval", "compare")]
    counts = Counter(r["run_id"] for r in rows if r["run_id"])
    unique = {r["run_id"]: r for r in rows if counts[r["run_id"]] == 1}
    trains = [r for r in rows if r["kind"] == "train"]
    pairs = [r for r in rows if r["kind"] == "compare"]
    groups = defaultdict(list)
    comparisons = defaultdict(list)
    for row in rows:
        if row["kind"] == "eval":
            parent = unique.get(row["source_run_id"])
            key = parent["record"] if parent and parent["kind"] == "train" else None
            groups[key].append(row)

    details = []
    for number, pair in enumerate(pairs, 1):
        details.extend([f"### C{number}", "",
                        f"{_text(pair['dataset'])} · {_text(pair['status'])} · {_links(root, pair)}", ""])
        for side in ("a", "b"):
            uid = pair[f"eval_{side}"]
            row = unique.get(uid)
            if row and row["kind"] == "eval":
                comparisons[uid].append(f"[C{number} {side.upper()}](#c{number})")
                label = f"{_text(row['model'])} · {_text(row['source_checkpoint'])}"
                target = f"{label} · {_links(root, row)}"
            else:
                target = f"평가 연결 불가 (ID 누락·중복 또는 대상 없음) {_text(uid)}"
            details.append(f"- {side.upper()} → {target}")
        details.append("")

    lines = [
        "# 학습 → 평가 → 비교", "",
        (
            f"[평가 보고서](index.md) · [전체 실행](../{root.parent.name}/detect/experiments.csv) · "
            f"[연구 기록](../{root.parent.name}/detect/EXPERIMENTS.md)"
        ), "",
        f"학습 {len(trains)}건 · 평가 {sum(map(len, groups.values()))}건 · 비교 {len(pairs)}건", "",
        "시각을 누르면 실행 기록이 열립니다. 비교 열의 A와 B는 평가의 입력 순서입니다.", "",
    ]
    for train in [*trains, None]:
        if train:
            evaluations = groups.get(train["record"], [])
            lines.extend([
                f"## {_text(train['model'])} · {_text(train['run_name'])}", "",
                f"{_text(train['dataset'])} · {_text(train['status'])} · {_links(root, train)}", "",
            ])
        elif groups.get(None):
            evaluations = groups[None]
            lines.extend(["## 사전 학습 가중치 또는 학습 연결 미확인", ""])
        else:
            continue
        if not evaluations:
            lines.extend(["연결된 평가 없음", ""])
            continue
        lines.extend(["| 모델 | 가중치 | 평가 데이터 / 분할 | 상태 | 평가 기록 | 비교 |",
                      "|---|---|---|---|---|---|"])
        for row in evaluations:
            refs = " · ".join(comparisons[row["run_id"]]) or "—"
            lines.append(
                f"| {_text(row['model'])} | {_text(row['source_checkpoint'])} | "
                f"{_text(row['dataset'])} / {_text(row['splits'])} | {_text(row['status'])} | "
                f"{_links(root, row)} | {refs} |"
            )
        lines.append("")
    return "\n".join([*lines, "## 비교 실행", "", *details]) + "\n"
