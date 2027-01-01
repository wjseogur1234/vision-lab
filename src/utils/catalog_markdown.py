"""Render the dataset catalog and its lineage from already verified rows."""

from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

from utils.dataset_paths import PROCESSED, SPLITS

STATUS = {"verified": "등록", "conflict": "등록 보류", "unregistered": "미등록"}
KIND = {"train": "학습", "eval": "평가", "compare": "비교"}


def _cell(value):
    return escape(str(value or "—"), quote=False).replace("|", "&#124;").replace("\n", " ")


def _link(label, url):
    return f"[{_cell(label)}]({quote(str(url), safe=':/?#=&%')})" if url else _cell(label)


def _group(row):
    if row["scope"] == "smoke":
        return "Smoke"
    return "혼합" if ", " in row["sources"] else row["sources"] or "기타"


def _diagram(rows, keys):
    # 단계별로 긴 이름이 나란히 놓이도록 위에서 아래로 읽는다.
    ids = {key: f"d{i}" for i, key in enumerate(rows, 1)}
    graph = ["```mermaid", "flowchart TD"]
    origins = {}

    def label(text):
        return escape(text.replace("\n", " "))

    for key in keys:
        row = rows[key]
        ident = ids[key]
        held = row["status"] == "conflict"
        title = label(row["name"]) + ("<br/>등록 보류" if held else "")
        graph.append(f'    {ident}["{title}"]')
        if held:
            graph.append(f"    style {ident} fill:#ffe0b2,color:#422900")
        parent = row["parent"]
        if parent in ids:
            if parent not in keys:
                graph.append(f'    {ids[parent]}["{label(rows[parent]["name"])}"]')
            graph.append(f"    {ids[parent]} --> {ident}")
        else:
            for origin in (parent or row["sources"] or "미확인").split(", "):
                source = origins.setdefault(origin, f"s{len(origins)}")
                graph.append(f'    {source}["{label(origin)}"] -.-> {ident}')
        frames = row["frames"]
        if frames in ids and frames != rows.get(parent, {}).get("frames"):
            if frames not in keys:
                graph.append(f'    {ids[frames]}["{label(rows[frames]["name"])}"]')
            graph.append(f'    {ids[frames]} -.->|프레임| {ident}')
        if row["fiftyone_split"]:
            name = label(row["fiftyone_name"])
            graph.append(f'    {ident} ==> v{ident}(["FiftyOne · {name}<br/>val · {row["val"]:,}장"])')
    return [*graph, "```", ""]


def _validation_section(rows, *, automatic):
    active = [key for key, row in rows.items() if row["fiftyone_split"]]
    section = [f"## FiftyOne 검수 · val {len(active)}개", ""]
    if not active:
        return [*section, "등록 정보가 일치하는 검증본이 없습니다.", ""]
    section += [
        "FiftyOne 이름은 MLflow 평가 실험명과 맞췄습니다. 표시 범위는 `val`입니다.",
        *(["새 val 평가·비교는 자동 연결됩니다. 과거 실행은 MLflow에서 `fiftyone.review=true`로 선택합니다.",
           "아래 실행 목록에는 실제로 연결된 Saved View 이름만 표시합니다."] if automatic else
          ["이미지와 정답 박스(`ground_truth`), 이미지·객체 메타데이터만 연결합니다.",
           "모델별 예측과 평가·비교 결과는 아래 MLflow 실행 목록에서 확인합니다."]), "",
        "| FiftyOne | 가공본 | 이미지 | 정답 박스 | 원본 파일 |", "|---|---|---:|---:|---|",
    ]
    ancestors = set()
    for key in active:
        row = rows[key]
        review = _link(row["fiftyone_name"], row["fiftyone_url"])
        folder = _link(row["name"], "../" + key)
        files = [_link("val.json", "../" + key + "/annotations/val.json")]
        if row["metadata_path"]:
            metadata = Path(row["metadata_path"]).relative_to(PROCESSED)
            for table in ("images.csv", "objects.csv"):
                files.append(_link(table, f"../{metadata}/{table}"))
        section.append(f"| {review} | {folder} | {row['val']:,} | {row['fiftyone_objects']:,} "
                       f"| {' · '.join(files)} |")
        current = key
        while current in rows and current not in ancestors:
            ancestors.add(current)
            current = rows[current]["parent"]
    section += ["", "### 검증본 계보", "",
                "점선은 원천과 프레임 입력, 실선은 데이터셋 파생, 굵은 화살표는 검수 연결입니다.",
                "CSV는 전체 분할을 포함합니다. `split=val`인 행만 검수 화면에 표시됩니다.", ""]
    section += _diagram(rows, [key for key in rows if key in ancestors])
    return section


def _lineage(rows, groups):
    page = ["# 데이터셋 계보", "", "[카탈로그로 돌아가기](README.md)", "",
            "실선은 부모에서 파생본으로, 점선은 원천 또는 프레임에서 첫 사용처로 이어집니다.",
            "주황색은 레지스트리 등록 보류를 뜻합니다. 다른 그룹에서 가져온 입력은 다시 표시합니다.", ""]
    if any(r["fiftyone_split"] for r in rows.values()):
        page += ["굵은 화살표는 현재 FiftyOne에 연결한 검증 분할입니다.", ""]
    for group, keys in sorted(groups.items()):
        page += [f"## {group} · {len(keys)}개", "", *_diagram(rows, keys),
                 "| 데이터셋 | 부모 또는 원천 | 변경 사항 및 보류 사유 |", "|---|---|---|"]
        for key in keys:
            row = rows[key]
            folder = _link(key, "../" + key if row["available"] else "")
            parent = _cell(row["parent"] or row["sources"])
            reason = _cell(row["reason"])
            if row["frame_count"]:
                users = [_link(r["name"], "../" + k if r["available"] else "")
                         for k, r in rows.items() if r["frames"] == key and not r["parent"]]
                if users:
                    reason += f"<br/>{row['frame_count']:,}장 → " + ", ".join(users)
            page.append(f"| {folder} | {parent} | {reason} |")
        page.append("")
    roots = defaultdict(list)
    for key, row in rows.items():
        if row["image_root"]:
            roots[row["image_root"]].append(key)
    if roots:
        page += ["## 이미지 공유 경로", "",
                 "이미지를 읽는 기준 폴더와 분할·라벨을 물려받은 부모는 다를 수 있습니다.",
                 "경로는 현재 `images` 링크 또는 원본 마운트를 기준으로 표시합니다.",
                 "하위 폴더가 원본 이미지나 추출 프레임을 다시 참조할 수 있습니다.", "",
                 "| 이미지 기준 폴더 | 가공본 수 | 사용하는 데이터셋 |", "|---|---:|---|"]
        for root, keys in sorted(roots.items()):
            users = "<br/>".join(_link(rows[k]["name"], "../" + k) for k in keys)
            page.append(f"| {_link(root, '../../../' + root)} | {len(keys)} | {users} |")
        page.append("")
    return "\n".join(page)


def _experiment_links(runs):
    # 실행 색인은 MLflow에서 가져온 현재 이름과 실행 URL을 함께 제공한다.
    links = {}
    for run in runs:
        name, url = run.get("experiment_name"), run.get("mlflow_url")
        if not name or not url or "/runs/" not in url:
            continue
        links[name] = url.rsplit("/runs/", 1)[0] + "/runs?workflowType=machine_learning"
    return links


def _experiment_summary(rows, grouped):
    table = []
    for key, row in rows.items():
        links = _experiment_links(grouped[key])
        if not links:
            continue
        labels = []
        for kind in KIND:
            names = sorted({r.get("experiment_name") for r in grouped[key]
                            if r["kind"] == kind and r.get("experiment_name") in links})
            labels.append(" · ".join(_link(n, links[n]) for n in names) or "—")
        review = _link(row["fiftyone_name"], row["fiftyone_url"]) if row["fiftyone_url"] else "—"
        dataset = _link(row["name"], "#" + key.replace("/", "-").lower())
        table.append(f"| {dataset} | {' | '.join(labels)} | {review} |")
    if not table:
        return []
    return ["## MLflow 실험과 FiftyOne 검수", "",
            "같은 가공본을 사용한 실험을 한 행에 모았습니다. 가공본을 누르면 실행 목록이 열립니다.",
            "", "| 가공본 | MLflow 학습 | MLflow 평가 | MLflow 비교 | FiftyOne |",
            "|---|---|---|---|---|", *table, ""]


def _dataset_tables(rows, groups, grouped):
    table = []
    if groups:
        table += ["## 전체 가공본과 실험 이력", "",
                "등록 보류는 분할 검증을 통과하지 못한 기존 입력입니다. 검수 연결과 별도로 표시합니다.",
                "프레임 입력은 가공본 수에 포함하고, 별칭과 메타데이터는 제외합니다.",
                "관련 실행에는 모든 상태의 실험을 포함합니다.",
                "", "```mermaid", "flowchart LR"]
        for i, (group, keys) in enumerate(sorted(groups.items())):
            counts = Counter(r.get("experiment_name") or "미분류"
                             for key in keys for r in grouped[key])
            label = escape(group).replace("\n", " ")
            table.append(f'    data["가공 데이터"] --> g{i}["{label} · {len(keys)}개"]')
            for j, (name, count) in enumerate(counts.items()):
                title = escape(name).replace("\n", " ")
                table.append(f'    g{i} --> run{i}_{j}["{title} · {count}건"]')
        table += ["```", "", "[원천별 전체 계보와 이미지 공유 경로](lineage.md)", ""]
    for group, keys in sorted(groups.items()):
        table.extend([f"### {group} · {len(keys)}개", "",
                    "| 데이터셋 | 부모 또는 원천 | Train / Val / Test | 레지스트리 | 관련 실행 | 검수 |",
                    "|---|---|---:|---|---|---|"])
        for key in keys:
            row = rows[key]
            title = _link(row["name"], "../" + key if row["available"] else "")
            parent = row["parent"] or row["sources"]
            if parent in rows:
                parent = rows[parent]["name"]
            sizes = " / ".join(f"{row[s]:,}" if row[s] is not None else "–" for s in SPLITS)
            if row["frame_count"]:
                sizes = f"프레임 {row['frame_count']:,}장"
            status = STATUS.get(row["status"], row["status"])
            if not row["available"]:
                status += " · 로컬 없음"
            n = Counter(r["kind"] for r in grouped[key])
            order = [*KIND, *sorted(n.keys() - KIND.keys())]
            label = " · ".join(f"{KIND.get(k, k)} {n[k]}" for k in order if n[k])
            anchor = "#" + key.replace("/", "-").lower()
            link = _link(label, anchor) if label else "—"
            name = f"{row['fiftyone_name']} · val" if row["fiftyone_split"] else "FiftyOne"
            review = _link(name, row["fiftyone_url"]) if row["fiftyone_url"] else "—"
            table.append(f"| {title} | {_cell(parent)} | {sizes} | {status} | {link} | {review} |")
        table.append("")
    return table


def _run_tables(rows, runs, grouped, index_dir, *, hide_search):
    table = []
    if grouped[None]:
        table.extend([f"미확인 실행 {len(grouped[None])}건은 아래에 별도로 표시합니다.", ""])
    if not runs:
        table.extend(["실험 색인에 실행이 없습니다.", ""])
    for key in [*rows, None]:
        if not grouped[key]:
            continue
        title = key.replace("/", "-") if key else "연결 미확인"
        search = "" if hide_search else " FiftyOne 검색어 |"
        columns = 5 if hide_search else 6
        table.extend([f"## {title}", "",
                    f"| 종류 | 모델 · MLflow | 실행 시각 | 분할 | 상태 |{search}",
                    "|---" * columns + "|"])
        for run in reversed(grouped[key]):
            label = (run.get("mlflow_run_name") or "").removeprefix(run["run_name"] + " ")
            model = _link(label or run["model"], run.get("mlflow_url"))
            stamp = _link(run["run_name"], "../../../" + str(index_dir / run["record"]))
            kind = KIND.get(run["kind"], run["kind"])
            search = "" if hide_search else f" {_cell(run.get('fiftyone_search'))} |"
            table.append(f"| {kind} | {model} | {stamp} | {_cell(run['splits'])} | "
                       f"{_cell(run['status'])} |{search}")
        table.append("")
    return table


def render(rows, runs, grouped, *, mode, index_dir, has_lineage):
    """Return the overview and lineage Markdown without reading or writing files."""
    present = Counter(row["scope"] for row in rows.values() if row["available"])
    counts = Counter(run["kind"] for run in runs)
    top = [
        "# 데이터셋 카탈로그", "",
        (f"**전체 가공본 {present['raw']}개 · Smoke {present['smoke']}개**　"
         f"학습 {counts['train']}건 · 평가 {counts['eval']}건 · 비교 {counts['compare']}건"),
        "",
        ("[계보와 변경 근거](lineage.md) · [전체 목록](datasets.csv) · "
         "[이전 이름](aliases.csv) · [실험 CSV](experiments.csv)"),
        "",
        "폴더명을 누르면 데이터를 열고 실행 수를 누르면 관련 실험으로 이동합니다.",
        "실행 시각은 로컬 기록, 모델명은 MLflow Run을 엽니다.",
        "",
    ]
    if has_lineage:
        top += ["[학습 → 평가 → 비교 전체 연결](../../../outputs/reports/lineage.md)", ""]
    groups = defaultdict(list)
    for key, row in rows.items():
        groups[_group(row)].append(key)
    top += _experiment_summary(rows, grouped)
    if mode in {"val", "manual"}:
        top += _validation_section(rows, automatic=mode == "val")
    top += _dataset_tables(rows, groups, grouped)
    top += _run_tables(rows, runs, grouped, index_dir, hide_search=mode == "manual")
    top += ["## 카탈로그 갱신", "",
            "자동 생성 파일입니다. 직접 수정한 내용은 재생성 시 사라집니다.",
            "프로젝트 루트에서 `docker compose run --rm lab python -m data.catalog`을 실행합니다.", ""]
    if mode == "val":
        top += ["FiftyOne이 시작하거나 평가·비교를 연결하면 검증본과 Saved View 목록도 갱신합니다.", ""]
    elif mode == "manual":
        top += ["검수 링크는 마지막으로 확인한 등록 목록과 분할·건수가 일치할 때 표시합니다.",
                "FiftyOne 등록을 바꿨다면 아래 명령으로 목록만 다시 읽습니다.", "",
                "```bash", "set -o pipefail",
                'docker compose exec -T fiftyone python -c "$(cat scripts/review/import_validation.py)" --catalog |',
                "  docker compose run --rm --no-deps -T lab python -m data.catalog --fiftyone-val",
                "```", ""]
    return "\n".join(top), _lineage(rows, groups)
