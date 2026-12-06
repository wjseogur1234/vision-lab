---
type: adr
version: "0.0.0"
status: 대체됨
superseded_by: adr-0004-short-run-dataset-names.md
tags: [training, logging, run-naming, mlflow]
sources: ["wiki/phase_1/analyses/training-logging-design.md", "wiki/requirements/mlflow-tracking-spec.md"]
created: 2026-12-05
updated: 2026-12-06
---

# ADR-0003 학습 실행 폴더 명명 규칙

## 상태

대체됨 (2026-12-06). [ADR-0004](adr-0004-short-run-dataset-names.md)가 대체한다.

## 맥락

실행 폴더는 로그와 체크포인트의 조회 기준이다.
MLflow에는 실행 폴더 이름을 표시한다.
기존 실행명에서 모델과 데이터셋을 바로 확인할 수 있다.
작업 종류가 늘면 경로에서 산출물을 구분해야 한다.
이름 규칙을 바꾸면 저장된 경로와 재개 명령에 영향을 준다.
[현행 MLflow 실행명 규격](../wiki/requirements/mlflow-tracking-spec.md#4-run-이름-규칙)

## 선택지

| 선택지 | 장점 | 단점 |
|---|---|---|
| 현재 `outputs/runs/<모델>_<데이터셋>/` 유지 | 기존 경로를 그대로 쓴다. | 작업 종류를 실행 기록에서 확인해야 한다. |
| 작업별 `train/`, `train-2/` | 기본명이 짧다. | 모델과 데이터셋을 확인하려면 기록을 열어야 한다. |
| 작업별 `<모델>_<데이터셋>/` | 작업 종류와 학습 대상을 경로에서 확인한다. | 경로가 한 단계 깊고 이름이 길다. |

## 결정

프로젝트 사용자는 2026-12-05에 작업별 경로를 선택했다.
상위 경로는 `outputs/runs/<task>/`다.
객체 탐지의 작업 이름은 `detect`다.
기본 경로는 `outputs/runs/detect/<모델>_<데이터셋>/`다.
같은 이름이 있으면 `-v2`, `-v3` 순서로 빈 경로를 찾는다.
사용자 지정 실행명에도 같은 접미사 규칙을 적용한다.

## 결과

작업 종류별로 실행 폴더를 찾을 수 있다.
MLflow 목록에서 기본 실행명의 모델과 데이터셋을 확인한다.
반복 실행명은 기존 MLflow 목록과 같은 형식을 유지한다.
새 산출물을 여는 코드와 명령은 작업 종류가 붙은 경로를 쓴다.
`aihub101-ped-v2-v2`처럼 데이터 버전과 반복 번호가 함께 나올 수 있다.
정확한 데이터셋 버전은 실행 기록에서 확인한다.

## 관련

- [학습 기록 설계 초안](../wiki/phase_1/analyses/training-logging-design.md#학습-결과-폴더-이름)
- [Ultralytics YOLO 학습 결과 경로](https://docs.ultralytics.com/modes/train/#where-training-results-are-saved)
