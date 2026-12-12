---
type: adr
version: "0.1.0"
status: 대체됨
superseded_by: adr-0011-detect-output-hierarchy-and-run-naming.md
tags: [mlflow, logging, run-naming, phase-2]
sources: ["adr/adr-0009-experiment-classification-and-log-separation.md", "wiki/phase_2/analyses/experiment-classification-log-design.md"]
created: 2026-12-11
updated: 2026-12-11
---

# ADR-0010 로컬 실행 폴더명과 MLflow Run Name 1:1 일치

## 상태

대체됨 (2026-12-11, [ADR-0011](adr-0011-detect-output-hierarchy-and-run-naming.md)이 폴더 위치·접두사·평가 구간 순서를 대체함). [ADR-0009](adr-0009-experiment-classification-and-log-separation.md)의 2번 결정(로컬 짧은 접두사와 MLflow Run Name 분리)을 보완한다.

## 맥락

- [ADR-0009](adr-0009-experiment-classification-and-log-separation.md)에서는 로컬 폴더를 `tr-NNN`·`ev-NNN`으로 짧게 두고 MLflow Run Name만 구조화 이름(`tr-008__yolo9_p2-s__...`)으로 정했다.
- 실제로 로컬 `outputs/runs/detect/`와 `outputs/eval/`을 탐색할 때 `run-001`·`ev-001` 같은 번호만으로는 어떤 모델·분할·실험인지 찾기 어렵다.
- 사용자가 MLflow UI의 Run Name과 로컬 폴더명을 동일하게 맞출 것을 요청했다(2026-12-11).

## 선택지

| 선택지 | 장점 | 단점 |
|---|---|---|
| A. 로컬은 짧은 `tr-NNN`·`ev-NNN` 유지 | 경로가 짧다 | 터미널·탐색기에서 폴더를 열 때마다 `run.json`이나 MLflow를 대조해야 한다 |
| B. **로컬 폴더명 == MLflow Run Name 1:1 일치** (선택) | MLflow UI와 로컬 폴더 이름이 완전히 같아 즉시 찾는다 | 폴더 이름이 최대 80자로 길어진다 |

## 결정

2026-12-11에 프로젝트 사용자가 선택지 B를 확정했다.

- 신규 실행 폴더는 MLflow Run Name과 동일한 구조화 이름을 쓴다.
  - 학습: `outputs/runs/detect/tr-<NNN>__<model>__<change.target>-<change.method>__<ds_short>/`
  - 평가: `outputs/eval/ev-<NNN>__<split>__<model_short>__<role_short>__<change.method>/`
  - 단독 추론: `outputs/infer/inf-<NNN>__<split>__<model_short>/`
  - 스모크: `outputs/smoke/sm-<NNN>__<model>__smoke/`
- 시퀀스 번호는 `run-<N>`, `<prefix>-<N>`, `<prefix>-<N>__*` 폴더의 최댓값 다음부터 자동 증가한다.
- 기존 `outputs/runs/detect/run-002~007`(5개)과 `outputs/eval/run-001~019`(19개)도 MLflow `person-detection/train`·`person-detection/eval` Run Name과 동일하게 이름을 바꾸고 `run.json`, `configs/eval/models.yaml`, MLflow `local.run_dir` 태그를 함께 동기화했다.

## 결과

- **얻는 것**: MLflow UI의 Run Name을 복사해 로컬 `outputs/`에서 바로 해당 폴더를 열 수 있다.
- **유의 사항**: 경로 길이는 최대 80자(허용 문자 `[a-z0-9_-]`)로 제한한다.
  기존 Phase 1·2 보고서의 `run-NNN` 표기는 과거 이력으로 유지한다.

## 관련

- 보완 대상: [ADR-0009 실험 분류 기준과 학습·평가 로그 계층 분리](adr-0009-experiment-classification-and-log-separation.md)
- 설계 문서: [experiment-classification-log-design](../wiki/phase_2/analyses/experiment-classification-log-design.md)
- 규격: [mlflow-tracking-spec](../wiki/requirements/mlflow-tracking-spec.md)
