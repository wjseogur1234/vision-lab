---
type: adr
version: "0.1.0"
status: 승인
superseded_by:
tags: [mlflow, experiment-tracking, run-naming]
phase: [1, 2]
sources:
  - wiki/specs/adr/adr-0012-experiment-and-run-identity.md
  - wiki/specs/tracking/mlflow-tracking-spec.md
  - ../src/tracking/layout.py
  - ../src/tracking/common.py
  - ../scripts/tracking/rename_experiments.py
created: 2026-12-29
updated: 2026-12-29
---

# ADR-0014 작업과 데이터셋 약칭으로 MLflow 실험 묶기

## 상태

승인 (2026-12-29). 프로젝트 사용자가 작업 중심 명명 규칙을 선택했다.

## 맥락

이전 실험명은 최대 57자였다. 목록에서 작업 종류가 잘렸다.
같은 검증셋의 여러 모델과 체크포인트를 한 그룹에서 조회해야 한다.
[기존 5개 그룹](../tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)의 Run 59개와 연결도 보존해야 한다.

## 선택지

| 기준 | 장점 | 비용 |
|---|---|---|
| 데이터셋 전체 이름과 연구 목적 | 출처가 바로 보인다 | 작업 종류가 끝에 있다 |
| 작업만 표시 | 이름이 짧다 | 릴리스마다 필터가 필요하다 |
| 작업과 데이터셋 약칭 | 작업과 릴리스를 함께 찾는다 | 약칭 충돌을 검사해야 한다 |

## 결정

[ADR-0012](adr-0012-experiment-and-run-identity.md)를 대체한다.
실험의 기본 이름은 `<작업>_<데이터셋 약칭>`이다.
데이터셋 버전은 약칭에 반영한다. 별도 실험 버전은 두지 않는다.
연구 목적과 평가 조건이 달라도 같은 그룹에 새 Run을 추가한다.
성능 비교 시 평가 조건을 대조한다.

기존 실행의 시각과 ID 연결 규칙은 유지한다.
작업 폴더는 `outputs/workspace/detect/<시각>/`이다.
MLflow Run 이름에 시각과 모델 키를 표시한다.
FiftyOne은 평가와 비교의 시각으로 검수 뷰를 구분한다.
학습 재개는 원래 폴더와 로컬 UUID, MLflow Run ID를 유지한다.

## 결과

[이관 명령](../../../../scripts/tracking/rename_experiments.py)으로 기존 ID를 유지한 채 그룹 이름을 바꾼다.
현재 그룹명은 MLflow에서 조회한다. 과거 실행 파일에는 당시 이름을 보존한다.
신규 릴리스에 약칭을 지정할 때 [기존 약칭](../../../../src/tracking/layout.py)과 중복되지 않는지 확인한다.
