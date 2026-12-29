---
type: adr
version: "0.1.1"
status: 대체됨
superseded_by: adr-0014-task-first-experiments.md
tags: [experiment-tracking, run-naming, mlflow, fiftyone, outputs]
phase: [1, 2]
sources:
  - wiki/specs/adr/adr-0009-experiment-classification-and-log-separation.md
  - wiki/specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md
  - wiki/specs/tracking/mlflow-tracking-spec.md
  - wiki/specs/evaluation/qualitative-evaluation.md
  - ../src/tracking/layout.py
  - ../src/tracking/run_index.py
  - ../src/eval/review_results.py
created: 2026-12-21
updated: 2026-12-29
---

# ADR-0012 실험 그룹과 개별 실행의 식별 기준

## 상태

승인 (2026-12-21). 프로젝트 사용자가 승인했다. 2026-12-20에 적용한 명명 규칙을 기록한다.
[ADR-0009](adr-0009-experiment-classification-and-log-separation.md)와
[ADR-0011](adr-0011-detect-output-hierarchy-and-run-naming.md)을 대체한다.

## 맥락

같은 데이터로 학습한 여러 모델을 MLflow에서 함께 비교해야 한다.
또한 평가 결과에서 원본 학습과 체크포인트를 찾을 수 있어야 한다.
실험 분류가 바뀔 때마다 폴더를 옮기면 가중치와 검수 기록의 참조가 끊길 수 있다.
자동 실행에서는 같은 시각에 시작한 작업도 구분해야 한다.

## 선택지

| 선택지 | 해결하는 문제 | 비용 또는 위험 | 근거 |
|---|---|---|---|
| 실행 유형별 그룹과 순번 | 학습과 평가를 따로 조회할 수 있다 | 유형마다 같은 번호가 생긴다. 번호만으로 원본을 찾기 어렵다 | [이전 폴더 규칙](adr-0011-detect-output-hierarchy-and-run-naming.md#결정) |
| 모델별 실험 그룹과 시각별 실행 | 같은 모델의 반복 실행을 찾기 쉽다 | 여러 모델의 결과가 서로 다른 그룹에 흩어진다 | [기존 학습 이관](../tracking/mlflow-tracking-spec.md#기존-학습-이관-2026-12-20) |
| 데이터셋·연구 목적별 그룹과 시각별 실행 | 여러 모델을 한 그룹에서 비교한다. 그룹을 바꿔도 실행 경로를 유지한다 | 모델을 찾을 때 색인이나 태그를 확인해야 한다 | [그룹과 폴더 생성 코드](../../../../src/tracking/layout.py) |

## 결정

실험은 데이터셋과 연구 목적으로 묶고, 개별 실행은 시작 시각으로 표시한다.
기록 간 연결은 실행 ID로 유지한다.

| 대상 | 적용 규칙 |
|---|---|
| MLflow Experiment | 기본값은 `<dataset>_<purpose>`다. `experiment_name`, `tracking.experiment` 순으로 명시한 이름을 우선한다 |
| 로컬 실행 | `outputs/runs/detect/YYYY-MM-DD-HH-MM-SS-ffffff/`에 저장한다. 한국 시각을 쓰고 경로가 겹치면 1마이크로초씩 늦춰 확보한다 |
| 실행 종류와 분할 | `run.json`의 `kind`는 `train`, `smoke`, `infer`, `eval`, `compare` 중 하나다. 데이터 분할은 `splits`에서 확인한다 |
| MLflow Run Name | MLflow에 기록한 실행은 로컬 폴더명과 같은 시각을 쓴다 |
| FiftyOne 저장 뷰 | 전체 평가는 평가 시각을 쓴다. 세부 판정에는 `-tp`, `-fp`, `-fn`을 붙인다. 비교 시각에는 `-improved` 또는 `-degraded`를 붙인다 |
| 실행 연결 | 로컬의 범용 고유 식별자(UUID)는 `run_id`, MLflow 발급 ID는 `mlflow.run_id`다. 학습을 재개하면 원래 폴더와 두 ID를 유지한다 |

ADR-0009의 변경 대상 태그, 모델 출처 추적, 설정 차이 기록과 대용량 예측의 로컬 보관 원칙을 유지한다.
스모크와 단독 추론은 로컬에만 기록한다.
ADR-0011의 로컬 폴더명과 MLflow Run Name 일치 원칙도 유지한다.
데이터 검수표와 검사 보고서는 [실행 목록 밖의 경로](../../overview.md#52-결과와-기록)에서 관리한다.

## 결과

- 기존 혼합 학습 5건을 `detect-person-all-640_baseline`에 모았다.
  [이관 결과](../tracking/mlflow-tracking-spec.md#기존-학습-이관-2026-12-20)에서 ID와 학습 이력을 확인한다.
- 폴더명만으로 모델이나 분할을 알 수 없다.
  [자동 색인](../../../../src/tracking/run_index.py)이 만드는 `experiments.csv`에서 `model`, `kind`, `splits`를 확인한다.
- 검수 뷰는 원본 실행의 시각을 따른다.
  [뷰 연결 코드](../../../../src/eval/review_results.py)는 이름과 원본 실행 기록을 대조한다.
  `train`, `val` 등 데이터 검수용 뷰의 이름은 유지한다.
- 과거 보고서의 실행 번호는 당시 기록을 읽을 때만 사용한다.
  [실행 대조표](../../records/experiments/baseline-comparison-e50.md#실행과-가중치-찾기)에서 현재 학습 폴더를 찾는다.

## 관련

- [실험명과 실행명](../tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)
- [실행 유형별 기록](../tracking/experiment-classification-log-design.md#31-experiment-생성분리-기준)
- [FiftyOne 저장 뷰](../evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)
- [과거 평가 이력](../../records/experiments/baseline-evaluation-report.md#과거-평가-이력)
