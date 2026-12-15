---
type: adr
version: "0.1.4"
status: 대체됨
superseded_by: adr-0006-mlflow-experiment-names.md
tags: [data, dataset-naming, dvc]
phase: [0]
sources: ["wiki/specs/adr/adr-0004-short-run-dataset-names.md"]
created: 2026-12-07
updated: 2026-12-15
---

# ADR-0005 가공 데이터셋의 첫 이름과 반복 생성

## 상태

[ADR-0006](adr-0006-mlflow-experiment-names.md)이 MLflow Experiment 이름을 변경했다.
데이터셋 이름과 실행 번호, 출처 태그 규칙은 승계했다.

## 결정

2026-12-07에 프로젝트 사용자가 첫 폴더에서 버전을 뺐다.
이전 규칙은 새 이름에도 이전 데이터셋의 번호를 이어 붙였다.
예를 들어 첫 `person` 데이터셋의 이름이 `person-v3`였다.

- 처음에는 요청한 이름을 쓴다. 축소본도 독립된 이름을 쓴다.
- 기본 생성에서 결과 폴더나 학습용 YAML 이름이 겹치면 `-v2`부터 빈 번호를 찾는다.
- 예를 들어 두 번째 `person`은 `person-v2`다. 두 번째 `person-mini`는 `person-mini-v2`다.
- 학습 실행 번호, MLflow experiment와 출처 태그는 [ADR-0004](adr-0004-short-run-dataset-names.md)의 규칙을 따른다.

## 기존 데이터

| 이전 이름 | 현재 이름 |
|---|---|
| `aihub101-ped-v2` | `aihub101-ped` |
| `person-v3` | `person` |
| `person-v3-mini` | `person-mini` |

학습 설정과 DVC 포인터는 현재 이름을 사용한다.
이전 학습 기록과 메타데이터의 생성 명령은 실행 당시 이름을 보존한다.
당시 이름으로 저장한 학습을 재개하려면 해당 버전의 데이터셋과 YAML 경로가 필요하다.
장소 분할 파일의 `v2`는 분할안의 버전이다. [데이터 분할 계획](../../plans/phase_0/data/dataset-split-plan.md#54-결과-구조)
