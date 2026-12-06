---
type: analysis
version: "0.0.0-draft.2"
tags: [training, mlflow, dvc, hydra]
sources: ["adr/adr-0004-short-run-dataset-names.md", "wiki/phase_1/analyses/training-logging-design.md", "wiki/requirements/mlflow-tracking-spec.md"]
created: 2026-12-06
updated: 2026-12-06
---

# 학습 이름 규칙 2차 구현과 검증

기준 커밋은 `86f80f1`이다. 검증은 `lab`에서 수행했다.
실행명, 데이터셋 이름과 출처 태그는 [ADR-0004](../../../adr/adr-0004-short-run-dataset-names.md)를 따른다.

## 작업 단위

| 단위 | 변경 | 확인 |
|---|---|---|
| W1 | 기본 MLflow experiment를 `person`으로 변경 | 추적 테스트 7개 통과 |
| W2 | 자동 번호와 지정 이름의 충돌 처리 | 전체 테스트 61개 통과 |
| W3 | 원본 폴더 이름과 DVC 해시 수집 | 전체 테스트 66개 통과 |
| W4 | 기본 데이터와 스모크 데이터를 새 이름으로 생성 | 전체 테스트 70개 통과. 기준 데이터와 YAML의 DVC 상태 일치 |
| W5 | 실제 학습, 스윕, 중단·재개 검증 | 아래 절차와 [설계 검증 기준](training-logging-design.md#2차-검증-기준) 참조 |
| W6 | 설계, MLflow 규격과 사용 안내 갱신 | 2차 검증 후 2026-12-06 발행. [학습 기록 설계 0.2.0](training-logging-design.md), [MLflow 기록 규격 0.3.0](../../requirements/mlflow-tracking-spec.md) |

## 데이터 생성과 확인

```bash
docker compose run --rm lab python scripts/build_coco.py name=person-v3
docker compose run --rm lab python scripts/build_coco.py name=person-v3-mini fraction=0.065
docker compose run --rm lab dvc add data/processed/person-v3 configs/data/person-v3.yaml
docker compose run --rm lab dvc status data/processed/person-v3.dvc configs/data/person-v3.yaml.dvc
```

기존 v2와 새 기준 데이터의 `metadata.yaml`에서 `summary` 전체가 일치했다.
기준 데이터의 train/val/test 이미지는 각각 60,326장, 12,928장, 12,927장이다.
mini는 각각 3,921장, 840장, 840장이다. 두 데이터의 `dataset_folder`도 일치했다.

## 통합 검증 절차

검증 전용 결과 루트를 사용한다.
아래 번호를 재현하려면 새 경로를 지정한다.

```bash
docker compose up -d mlflow
P=outputs/verification/naming-v2
docker compose run --rm lab python scripts/train.py experiment=smoke project="$P"
docker compose run --rm lab python scripts/train.py experiment=smoke project="$P"
docker compose run --rm lab python scripts/train.py experiment=smoke project="$P" name=baseline
docker compose run --rm lab python scripts/train.py experiment=smoke project="$P" name=baseline
docker compose run --rm lab python scripts/train.py -m experiment=smoke project="$P" train.batch=8,16
docker compose run --rm lab python scripts/train.py experiment=smoke project="$P" tracking=none
```

로컬 `run.json`의 UUID, 폴더 이름, 출처를 확인한다.
`mlflow_run_id`로 서버에서 같은 Run을 조회한다.
스윕은 작업별 설정과 `hydra_job_num`을 함께 확인한다.

## 통합 검증 결과

GPU 스모크 학습 7회가 각각 한 에폭을 마쳤다.
모든 실행의 로컬 UUID가 달랐다.

| 실행 | 생성된 폴더 | MLflow 조회 |
|---|---|---|
| 자동 이름 2회 | `run-001`, `run-002` | `person`에서 같은 표시 이름 확인 |
| 지정 이름 2회 | `baseline`, `baseline_2` | 각 폴더의 UUID와 서버 태그 일치 |
| 배치 8·16 스윕 | `run-003`, `run-004` | 두 Run에 각각 지표 기록. 로컬 스윕 ID는 같고 작업 번호는 0·1 |
| `tracking=none` | `run-005` | 로컬 ID 필드 `mlflow_run_id`는 `null`. 서버에서 해당 UUID로 조회한 결과 0건 |

6개 MLflow Run 모두 mini의 원본 폴더 태그가 일치했다.
DVC 포인터가 없는 mini의 해시는 `unknown`이었다.

## 보완 검증

- **추적 데이터** — `tracked-source/`에서 `person-v3`로 학습을 시작했다. 로컬과 MLflow의 태그를 조회한 뒤 의도적으로 중단했다. 전체 데이터의 학습 성능은 측정하지 않았다.
- **재개** — 검증 루트의 `resume-check/`에 소량 데이터(`fraction=0.001`)를 따로 만들었다. CPU 학습을 첫 체크포인트 저장 후 중단했다. `baseline_2/`를 지정해 2번째 에폭을 마쳤다.
- **설계의 스윕 예시** — 같은 소량 데이터로 배치 16·32를 실행했다. 각 작업은 `sweep-16-32/` 아래에 독립된 폴더를 만들었다.
- **이전 폴더 재개** — `tests/scripts/test_train.py`에서 1차 형식의 이름으로 재개 경로와 MLflow ID를 검사했다. 기존 실험의 가중치와 기록은 읽고 쓰지 않았다.
