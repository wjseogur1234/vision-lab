"""원본과 전환 증거를 대조해 한국어 결과 보고서와 분리 커밋 후보를 만든다."""

import re
from collections import Counter
from pathlib import Path

from src.migrations.dataset_identity.batches import (
    BASE,
    BATCHES,
    HEAD,
    atomic_text,
    csv_text,
    require,
)
from src.migrations.dataset_identity.plan import PLAN, STATE, git

from utils.file_io import read_csv, read_json, read_yaml, sha256_file

USER = {
    "docs/wiki/plans/phase_2/data/codex-dataset-migration.md",
    "docs/wiki/plans/phase_2/data/dataset-migration-plan.md",
    "docs/wiki/specs/data/dataset-identity.md",
}


def changes():
    paths = set(git("diff", "--name-only", HEAD).splitlines()) | set(
        git("ls-files", "--others", "--exclude-standard").splitlines()
    )
    paths.discard("")
    groups = {
        "docs(data): 릴리스 식별과 이전 경로 복구 절차 기록": [],
        "feat(data): 데이터셋 UID와 실행 입력 연결 및 검증된 폴더 이관": [],
        "test(data): 데이터셋 지문과 조회·롤백 회귀 검증": [],
    }
    for f in sorted(paths - USER):
        group = (
            0 if f.endswith(".md") or f.startswith("docs/") else 2 if f.startswith("tests/") else 1
        )
        groups[list(groups)[group]].append(f)
    lines = [
        "# 분리 커밋 후보",
        "",
        "사용자 요청에 따라 중간 커밋을 만들었다. 원격으로 푸시하지 않았다.",
        "",
        "실제 커밋은 다음과 같다.",
        "",
        *[
            "- " + line
            for line in git("log", "--reverse", "--oneline", f"{HEAD}..HEAD").splitlines()
        ],
        "",
    ]
    for message, files in groups.items():
        lines.append(f"## `{message}`")
        lines.extend(f"- `{f}`" for f in files)
        lines.append("")
    lines += [
        "## 작업 전부터 있던 사용자 문서",
        "",
        "아래 문서는 원본 그대로 유지했다. 문서 링크를 배포할 때 포함 여부를 확인한다.",
    ]
    lines.extend(f"- `{f}`" for f in sorted(USER))
    atomic_text(BASE / "commit-candidates.md", "\n".join(lines) + "\n")


def main():
    post = read_json(STATE / "postflight.json")
    after = BASE / "isolated-after/outputs/verification"
    replay = read_json(after / "compare.json")
    resume = read_json(after / "resume-check.json")
    proof = read_json(BASE / "representative.json")
    db = read_json(BASE / "runs-after.json")["db"]
    restored = read_json(STATE / "restored.json")
    candidates = {
        r["aliases"][0]: r for b in BATCHES for r in read_yaml(BASE / b / "candidates.yaml")
    }
    moves = read_csv(PLAN)
    rows = {r["name"]: r for r in read_csv(BASE / "datasets.csv")}
    versions = Counter(r["physical_status"] for r in moves)
    require(
        versions["renamed"] == len(read_json(STATE / "stage-3.json")) == 17,
        "전체 이동 결과 확인 필요",
    )
    require(versions["held"] == 8, "보류 건수 확인 필요")
    require(len(resume) == 5 and replay["changes"]["unchanged"] == 27389, "회귀 검증 누락")
    require(git("merge-base", HEAD, "HEAD") == HEAD, "기준 커밋 이력 확인 실패")
    results = []
    table = []
    paused = []
    for m in moves:
        old = m["old_name"]
        ds = rows[old]
        moved = m["physical_status"] == "renamed"
        new = m["new_name"] if moved else old
        folder = Path(m["new_path"] if moved else m["old_path"])
        require(
            folder.is_dir() and not folder.is_symlink() and Path(m["old_path"]).samefile(folder),
            "경로 검증 실패",
        )
        expected = candidates[old]["fingerprints"]
        if moved:
            receipt = read_json(STATE / m["uid"] / "verified.json")
            actual = receipt["fingerprints"]
            require(expected == actual, "지문 차이")
            require(folder.stat().st_ino == receipt["inode"], "폴더가 다시 바뀌었습니다.")
            state = "이동"
        else:
            state = "사본 유지" if m["release_key"] else "중복 보류"
            actual = {}
            paused.append(f"| `{old}` | {m['reason']} |")
        row = {
            **m,
            "candidate_name": candidates[old]["canonical_name"],
            "current_path": str(folder),
            "current_pointer": str(folder.with_suffix(".dvc")) if m["dvc_pointer"] else "",
            "images": ds["images"],
            "after_fingerprint": actual.get("dataset", ""),
            "images_before": expected["images"],
            "images_after": actual.get("images", ""),
            "annotations_before": expected["annotations"],
            "annotations_after": actual.get("annotations", ""),
            "splits_before": expected["splits"],
            "splits_after": actual.get("splits", ""),
            "tree_sha256": restored["datasets"][old]["tree"],
        }
        results.append(row)
        key = "`" + m["release_key"] + "`" if m["release_key"] else "미발급"
        table.append(
            f"| {m['profile']} | `{old}` | `{new}` | {int(ds['images']):,} | {key} | {state} |"
        )
    atomic_text(BASE / "rename-results.csv", csv_text(results))
    tests = (BASE / "final-pytest.log").read_text()
    match = re.search(r"(\d+) passed", tests)
    require(
        match
        and "failed" not in tests
        and "All checks passed" in (BASE / "final-ruff.log").read_text(),
        "최종 검사 누락",
    )
    changes()
    stage5 = BASE / "isolated/outputs/verification"
    start = read_json(stage5 / "start.json")
    end = read_json(stage5 / "end.json")
    proof_digests = read_json(stage5 / "compare.json")
    data = read_json(BASE / "batches.json")
    registered = data["registrations"]["verified"]
    lines = [
        "# 데이터셋 식별 체계 및 물리 이동 결과",
        "",
        f"기준 브랜치는 `feat/phase2-eval`, 커밋은 `{HEAD}`이다.",
        "작업 대상은 full 19개와 smoke 6개다. 보조 metadata 디렉터리는 제외했다.",
        "실제 폴더 17개를 이동했다. full 13개, smoke 4개다. 기존 경로는 상대 링크로 유지했다.",
        "같은 UID의 별도 사본 2개와 분할 간 이미지 중복 6개는 이동하지 않았다.",
        "요청한 중간 커밋은 로컬에만 있다. 원격으로 푸시하지 않았다.",
        "",
        "## 폴더별 변경 전후",
        "",
        "물리 위치는 `data/processed/{profile}/{이름}`이다. 표의 이동 행만 실제 디렉터리 이름이 달라졌다.",
        "프레임 수는 추출 파일 기준이다. COCO 수량은 해당 분할 전체 기준이다.",
        "동일 입력과 공유 이미지는 폴더별로 각각 집계했다.",
        "",
        "| 프로필 | 이전 이름 | 현재 실제 이름 | 이미지 | 발급한 키 | 판정 |",
        "|---|---|---|---:|---|---|",
        *table,
        "",
        "이름·UID·경로·기존 포인터·Run·의존 관계·롤백 명령은 [변경 계획](rename-plan.csv)에 있다.",
        "기존 해시와 이동 후 구성별 전체 해시 및 신규 포인터는 [결과 CSV](rename-results.csv)에 있다.",
        "미발급 후보명은 참고용이다. 미이동 행의 이동 후 지문은 비워 두었다.",
        "",
        "## 원본과 실행 검증",
        "",
        f"- 기존 Run {post['runs']}개와 MLflow 지표 {db['metrics']:,}행을 보존했다. 원래 실행 파일·가중치·보고서·아티팩트 해시 및 DB 행을 비교했다. [검증 전](runs-before.json)과 [검증 후](runs-after.json)가 같다.",
        "- 학습 5개, 평가 32개, 비교 22개다. 원래 평가·비교의 입력 76행은 검증된 UID에 연결했다. 학습 20행은 원래 데이터 복원에 성공했으나 분할 중복으로 새 키를 발급하지 않았다.",
        f"- 대표 평가 `{proof['eval']['run_id']}`에서 학습 `{proof['train']['run_id']}`까지 확인했다. 가중치 전체 SHA-256은 `{proof['checkpoint']}`이다.",
        f"- 격리 복제본에서 학습을 100 → 101에폭으로 연장했다. 옵티마이저 상태 {start['optimizer_states']}개, EMA 갱신 {start['ema_updates']:,} → {end['ema_updates']:,}회다. global_step 필드는 없다.",
        f"- 이동 후 {len(resume)}개 학습의 재개 준비를 재검사했다. [실제 체크포인트 정보](isolated-after/outputs/verification/resume-check.json)를 참조한다. 상태 확인과 한 에폭 실행을 구분했다.",
        f"- 동일 모델로 전체 val 27,389장을 재추론했다. 이동 전·후 모두 기존 metrics.json·matches.jsonl·per_image.csv·slices.csv와 바이트가 같다. 지표 파일 SHA-256은 `{proof['metrics']}`이다.",
        f"- 예측 필드 중 처리 시간만 이동 전 {proof_digests['latency_only']:,}행, 이동 후 {replay['latency_only']:,}행에서 달랐다. 평가 기준은 저장 지표 차이 0이다. 비교기는 개선 0, 저하 0, 동일 27,389장으로 판정했다.",
        "- [이동 전 비교](isolated/outputs/verification/compare.json) · [이동 후 비교](isolated-after/outputs/verification/compare.json) · [색인 검사](isolated-after/outputs/verification/index-54.json)",
        "",
        "## 데이터 및 서비스",
        "",
        "- 이동 건마다 inode와 파일 트리, 원본 COCO 바이트, 이미지별 SHA-256, 샘플별 실제 분할과 그룹을 대조했다. 110 검수 2분할의 두 번째 릴리스는 학습 박스 12개를 추가하고 1개를 제외했다. 기존 v3의 검증 분할은 v2와 같다.",
        "- 외부 원본 169,816개를 별도 보존했다. 프레임 두 종류는 각각 영상 89개에서 검증했다. 원본 영상 자체는 외부 저장소에 유지했다.",
        f"- [독립 복원 시험](physical/restored.json)에서 DVC 포인터 {restored['pointers']}개와 별도 보존본으로 25개 폴더를 복원했다. 데이터와 설정만 집계한 수다. DVC 원격은 없다. 로컬 복구 자료는 같은 호스트의 `recovery-b2242be/`에 있다.",
        "- 이동 전 포인터와 신규 포인터의 커밋을 구분했다. [신규 포인터 근거](physical/pointer-revisions.csv)와 과거 MLflow 데이터 URI 4건을 확인했다.",
        f"- FiftyOne의 등록본은 {post['datasets']}개다. {registered}개를 릴리스에 연결했다. 나머지 4개도 검수 기록을 유지했다. [사후 점검](physical/postflight.json)을 참조한다.",
        f"- Chrome에서 17개 등록본의 그리드·표본 수·ground_truth 필드를 확인했다. 이동 후 실제 미디어 응답 {post['media']}건이 성공했다. [이동 전](browser/before.json) · [이동 후](browser/after.json)",
        "- 예측 2건과 비교 1건의 연결 시험은 검수 DB 복제본에서 수행했다. 운영 검수본에 평가를 추가하지 않았다. 운영 컬렉션별 dbHash가 원래 백업과 같다.",
        f"- [pytest](final-pytest.log) {match.group(1)}개와 [Ruff](final-ruff.log)가 통과했다. 격리 공간에서만 신규 생성 및 설정 충돌 검사를 수행했다. [신규 입력](isolated-after/outputs/verification/new-dataset.json) · [학습 초기화](isolated-after/outputs/verification/training.json)",
        "",
        "## 보류와 복구",
        "",
        "| 기존 이름 | 보류 사유 |",
        "|---|---|",
        *paused,
        "",
        "사본은 원본과 하나의 키를 쓴다. 등록 ID와 각 포인터가 달라 병합과 삭제는 하지 않았다. 분할 중복은 원본에서 제거하지 않았다. 별도 배정과 검증 후 새 릴리스로 관리한다.",
        "실패 주입으로 롤백을 검증했다. [복원 증거](physical/rehearsal.json)를 참조한다. 실제 변경을 되돌릴 때는 작업 중 쓰기를 멈추고 [계획](rename-plan.csv)의 이동 완료 행을 역순으로 처리한다.",
        "프로젝트 루트에서 `docker compose run --rm lab python src/migrations/dataset_identity/physical.py rollback <UID>`를 사용한다. 이전 포인터·링크·레지스트리와 전체 지문이 맞는지 확인한다.",
        "이후 생성한 기록은 별도로 보존한다. 신규 설정으로 부팅한 서비스는 기존 마운트를 확인한 후 기동한다. 운영 DB를 일괄 교체하지 않는다.",
        "세부 명령은 [도구 안내](../../src/migrations/README.md)와 [진행 기록](migration-progress.md)에 있다.",
        "",
        "## 변경 파일",
        "",
        "[문서·코드·테스트별 전체 파일과 커밋 후보](commit-candidates.md)를 참조한다.",
    ]
    atomic_text(BASE / "migration-report.md", "\n".join(lines) + "\n")
    print(versions, sha256_file(BASE / "migration-report.md"))


if __name__ == "__main__":
    main()
