"""비교 기준 Run 대비 설정 차이(Configuration Diff) 계산 유틸 (ADR-0009)."""

from collections.abc import Collection
from pathlib import Path

from utils.file_io import write_json

DEFAULT_IGNORED_KEYS = frozenset(
    {
        "name",
        "resume",
        "run_dir",
        "output_root",
        "project",
        "log_level",
        "log_levels",
        "tracking.uri",
        "tracking.description",
        "tracking.baseline_run_id",
        "tracking.current_best_run_id",
    }
)


def differing_keys(before: dict, after: dict, ignore: Collection[str] = ()) -> list[str]:
    """추가·삭제·변경된 키를 정렬한다. 키 누락과 명시한 None을 구분한다."""
    return sorted(
        key
        for key in (before.keys() | after.keys()) - set(ignore)
        if key not in before or key not in after or before[key] != after[key]
    )


def flatten_config(data: dict | None, prefix: str = "") -> dict[str, object]:
    """중첩 딕셔너리를 점 표기법 키로 평탄화한다."""
    if not isinstance(data, dict):
        return {}
    flat: dict[str, object] = {}
    for key, value in sorted(data.items(), key=lambda item: str(item[0])):
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict) and value:
            flat.update(flatten_config(value, full_key))
        else:
            flat[full_key] = value
    return flat


def _is_ignored(key: str, ignored_keys: Collection[str]) -> bool:
    return any(key == pattern or key.startswith(f"{pattern}.") for pattern in ignored_keys)


def format_diff_summary(
    changed: list[dict],
    added: list[dict],
    removed: list[dict],
    *,
    max_items: int = 3,
    max_len: int = 200,
) -> str:
    """MLflow tag(`diff.summary`)용 핵심 변경 요약을 만든다."""
    tokens: list[str] = []
    for item in changed:
        tokens.append(f"{item['key']}:{item['baseline']}->{item['current']}")
    for item in added:
        tokens.append(f"+{item['key']}={item['current']}")
    for item in removed:
        tokens.append(f"-{item['key']}")
    if not tokens:
        return "none"

    shown = tokens[:max_items]
    extra = len(tokens) - len(shown)
    text = ", ".join(shown)
    if extra > 0:
        text = f"{text} (+{extra})"
    if len(text) > max_len:
        return text[: max_len - 3].rstrip() + "..."
    return text


def compute_config_diff(
    baseline_cfg: dict | None,
    current_cfg: dict,
    *,
    baseline_run_id: str | None = None,
    baseline_run_name: str | None = None,
    ignored_keys: Collection[str] = DEFAULT_IGNORED_KEYS,
    status: str | None = None,
) -> dict:
    """기준 설정과 현재 설정의 구조적 diff 문서를 생성한다."""
    ignored_sorted = sorted(ignored_keys)
    if baseline_cfg is None:
        final_status = status or ("no_baseline" if not baseline_run_id else "baseline_config_unavailable")
        return {
            "schema_version": 1,
            "status": final_status,
            "baseline_run_id": baseline_run_id or "none",
            "baseline_run_name": baseline_run_name or "none",
            "ignored_keys": ignored_sorted,
            "changed": [],
            "added": [],
            "removed": [],
            "change_count": 0,
            "summary": "none",
        }

    base_flat = {
        k: v for k, v in flatten_config(baseline_cfg).items() if not _is_ignored(k, ignored_keys)
    }
    curr_flat = {
        k: v for k, v in flatten_config(current_cfg).items() if not _is_ignored(k, ignored_keys)
    }

    changed: list[dict] = []
    added: list[dict] = []
    removed: list[dict] = []

    for key in differing_keys(base_flat, curr_flat):
        if key not in base_flat:
            added.append({"key": key, "current": curr_flat[key]})
        elif key not in curr_flat:
            removed.append({"key": key, "baseline": base_flat[key]})
        else:
            changed.append({"key": key, "baseline": base_flat[key], "current": curr_flat[key]})

    total = len(changed) + len(added) + len(removed)
    summary = format_diff_summary(changed, added, removed)
    return {
        "schema_version": 1,
        "status": status or "ok",
        "baseline_run_id": baseline_run_id or "none",
        "baseline_run_name": baseline_run_name or "none",
        "ignored_keys": ignored_sorted,
        "changed": changed,
        "added": added,
        "removed": removed,
        "change_count": total,
        "summary": summary,
    }


def diff_tags(diff_doc: dict) -> dict[str, str]:
    """config_diff 문서에서 MLflow `diff.*` 태그 3개를 추출한다."""
    count = int(diff_doc.get("change_count") or 0)
    summary = str(diff_doc.get("summary") or "none").strip() or "none"
    return {
        "diff.has_changes": "true" if count > 0 else "false",
        "diff.count": str(count),
        "diff.summary": summary[:200],
    }


def write_config_diff(path: Path, diff_doc: dict) -> Path:
    path = Path(path)
    write_json(path, diff_doc)
    return path
