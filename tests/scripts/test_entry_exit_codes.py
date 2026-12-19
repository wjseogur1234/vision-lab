"""진입점이 예상한 오류를 로그 한 줄과 종료 코드로 끝내는지 검증한다."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run(script, *args):
    return subprocess.run(
        [sys.executable, f"scripts/{script}.py", *args],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def test_compare_models_without_runs_is_usage_error():
    result = run("eval/compare_models")
    assert result.returncode == 2
    assert "run_a와 run_b를 모두 지정하세요." in result.stderr
    assert "Traceback" not in result.stderr


def test_extract_child_frames_with_missing_split_plan_exits_1(tmp_path):
    result = run(
        "data/extract_child_frames",
        "--split-plan",
        str(tmp_path / "none.yaml"),
        "--output-dir",
        str(tmp_path / "out"),
    )
    assert result.returncode == 1
    assert "프레임 추출 실패" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "out").exists()


def test_extract_child_frames_without_child_zone_exits_1(tmp_path):
    plan = tmp_path / "plan.yaml"
    plan.write_text("splits: {}\n", encoding="utf-8")
    result = run("data/extract_child_frames", "--split-plan", str(plan))
    assert result.returncode == 1
    assert "프레임 추출 실패: 키 없음 'child_zone' (preparation.py:" in result.stderr


def test_propose_splits_with_missing_manifest_exits_1(tmp_path):
    output = tmp_path / "plan.yaml"
    result = run(
        "data/propose_splits", f"manifest={tmp_path / 'none.csv'}", f"output={output}"
    )
    assert result.returncode == 1
    assert "분할 안 생성 실패" in result.stderr
    assert not output.exists()
