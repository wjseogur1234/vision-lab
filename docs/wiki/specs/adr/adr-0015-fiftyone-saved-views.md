---
type: adr
version: "0.1.0"
status: 승인
superseded_by:
tags: [fiftyone, mlflow, review]
phase: [2]
sources:
  - wiki/specs/adr/adr-0014-task-first-experiments.md
  - wiki/specs/evaluation/qualitative-evaluation.md
  - ../src/tracking/run_identity.py
  - ../src/tracking/review_links.py
  - ../scripts/review/fiftyone/results.py
created: 2026-12-29
updated: 2026-12-29
---

# ADR-0015 모델과 체크포인트로 FiftyOne 검수 뷰 찾기

## 상태

승인 (2026-12-29). 프로젝트 사용자가 B안을 선택했다.
[ADR-0014](adr-0014-task-first-experiments.md)의 FiftyOne 표시 규칙만 변경한다.
MLflow 실험명과 Run 이름, 작업 폴더 규칙은 유지한다.

## 맥락

[110 검증셋](../../records/experiments/detection-v2-results.md#1-비교-기준과-검증-범위)에 평가 16건과 비교 11건이 있다.
시각으로 구분한 뷰 86개에서 모델과 체크포인트를 찾기 어렵다.

## 선택지

| 선택지 | 장점 | 비용 |
|---|---|---|
| A. 실험명 포함 | MLflow 그룹까지 보인다 | 선택한 데이터셋 정보가 매번 반복된다 |
| B. 모델·체크포인트·판정 | 목록 앞에서 모델과 가중치를 확인한다 | 동일 조건 재실행을 구분해야 한다 |

## 결정

B안을 적용한다. 실행 UUID와 MLflow Run ID로 원본을 확인한다.
이름이나 URL이 겹치면 새 Run의 뷰에만 ID를 덧붙인다.
[검수 앱](../../../../scripts/review/fiftyone/results.py)이 실제로 저장한 뷰만 Run 설명에 연결한다.

## 결과

이전 뷰의 URL이 바뀐다. [검수 절차](../evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)에서 새 주소를 찾는다.
검수 필드와 필터는 보존한다. 검색용 이름과 원본 실행 기록을 따로 관리한다.
