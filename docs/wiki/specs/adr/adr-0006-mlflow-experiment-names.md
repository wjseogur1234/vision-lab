---
type: adr
version: "0.1.2"
status: 대체됨
superseded_by: adr-0009-experiment-classification-and-log-separation.md
tags: [training, logging, mlflow]
phase: [1]
sources: ["wiki/specs/adr/adr-0005-processed-dataset-names.md", "wiki/specs/tracking/mlflow-tracking-spec.md"]
created: 2026-12-07
updated: 2026-12-15
---

# ADR-0006 MLflow Experiment를 문제 단위로 명명

## 결정

2026-12-07에 프로젝트 사용자가 `person-detection`을 선택했다.
보행자 탐지라는 목표가 같으면 여러 출처의 Run을 한 Experiment에서 비교한다.
이 규칙은 신규 MLflow Run부터 적용한다.
데이터셋 명명, 실행 번호, 출처 태그는 [ADR-0005](adr-0005-processed-dataset-names.md)의 규칙을 승계한다.

## 근거

기존 이름 `person`은 클래스와 기본 데이터셋 이름으로도 쓰인다.
`person-detection`은 목록에서 탐지 목표까지 보여 준다.
`cctv-person-detection`도 검토했다. 원본 데이터 출처는 각 Run의 `dataset_source` 태그에서 확인한다.
MLflow는 같은 목표의 Run을 Experiment로 묶는다. [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/#experiments)

## 기존 기록

이전 결과를 찾을 때는 원래 Experiment를 연다.
재개 시에는 로컬에 저장된 MLflow Run ID를 사용한다.
이름 변경 전후의 결과를 비교할 때는 두 Experiment에서 실행을 찾는다. [MLflow 기록 규격](../tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)
