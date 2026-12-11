---
type: analysis
version: "0.0.0-draft.5"
tags: [training, mlflow, dvc, hydra]
sources: ["adr/adr-0004-short-run-dataset-names.md", "adr/adr-0006-mlflow-experiment-names.md", "wiki/phase_1/analyses/training-logging-design.md", "wiki/requirements/mlflow-tracking-spec.md"]
created: 2026-12-06
updated: 2026-12-08
---

# 학습 이름 규칙 2차 구현과 검증

이 페이지는 실행 기록의 현재 조회 방법을 먼저 설명한다.
그 뒤에 2026-12-06의 2차 구현과 검증 기록을 둔다.

> [!note] 갱신됨 (2026-12-07)
> 현재 조회 예시를 앞으로 옮겼다.
> 2026-12-06 검증 기록은 당시 이름, 경로, Run ID, 수치를 그대로 둔다.
> 당시 Experiment는 `person`, 데이터셋은 `person-v3`였다.
> 현재 Experiment는 `person-detection`이다. [ADR-0006](../../../adr/adr-0006-mlflow-experiment-names.md)
> 현재 데이터셋은 `person`과 `person-mini`다. [ADR-0005](../../../adr/adr-0005-processed-dataset-names.md)

## 실제 실행 기록 확인

실행 목적에 따라 설정과 결과 루트가 다르다(2026-12-07 설정 기준).
[스모크 설정](../../../../configs/train/experiment/smoke.yaml) · [기준선 설정](../../../../configs/train/experiment/baseline.yaml)

| 실행 목적 | 설정 | 데이터, 에폭 | 결과 루트 | 기본 추적 |
|---|---|---|---|---|
| 학습·로그·체크포인트 동작 확인 | `experiment=smoke` | `person-mini`, 1에폭 | `outputs/smoke/` | `none` |
| 기준선 모델 성능 평가 | `experiment=baseline` | `person`, 기본 100에폭 | `outputs/runs/detect/` | `mlflow` |

- 일반 스모크는 MLflow 서버 없이 실행한다.
- 스모크에 `tracking=mlflow`를 지정해도 결과 루트는 `outputs/smoke/`다.
- 두 결과 루트는 실행 번호를 따로 매긴다. 둘 다 `run-001`부터 시작한다.

아래 그림은 두 결과 루트의 예다.
2026-12-07에 실제로 확인한 실행 폴더는 `outputs/smoke/run-001/`이다.

```text
outputs/
├── smoke/                 # experiment=smoke
│   ├── run-001/           # 2026-12-07 확인. tracking=none
│   └── run-002/           # 다음 스모크
├── runs/detect/           # experiment=baseline, 기본 학습
│   └── run-001/           # 첫 기준선. 스모크 번호와 무관하다
├── sweeps/<스윕 ID>/      # 스윕 설정
└── mlflow/                # MLflow 서버의 DB와 파일
```

### 로컬에서 설정과 가중치 확인

프로젝트 루트에서 실행 상태와 마지막 에폭의 지표를 읽는다.

```bash
R=outputs/smoke/run-001
docker compose run --rm lab cat "$R/run.json"
docker compose run --rm lab tail -n 1 "$R/metrics.jsonl"
```

기준선은 `R=outputs/runs/detect/run-001`처럼 경로만 바꾼다.

| 확인할 내용 | 실행 폴더 안의 파일 | 2026-12-07 스모크 `run-001`의 값 |
|---|---|---|
| 요청한 설정 | `config.yaml` | 모델 `yolox-s`, 데이터 `person-mini`, 배치 16, 이미지 크기 640, 1에폭, `tracking.kind=none` |
| 명령줄 변경 | `overrides.yaml` | `experiment=smoke` |
| 실행 상태와 오류 | `run.json`, `execution.log` | `execution.status=completed`, `mlflow_run_id=null` |
| 학습 진행 | `train.log`, `status.json` | `completed_epochs=1`, `best_epoch=1` |
| 에폭별 학습 지표 | `metrics.jsonl` | 에폭 1의 `train/loss`, `metrics/mAP50` 등 |
| 출력 가중치 | `weights/best.pt`, `weights/last.pt` | 두 파일이 있다. 재개에는 `last.pt`를 쓴다. |

`mlflow_run_id`가 `null`이면 MLflow에 이 실행의 Run이 없다.
나중에 서버를 켜도 이 실행은 자동 등록되지 않는다.

### MLflow에서 같은 실행 확인

`tracking=mlflow`로 시작한 실행만 MLflow에 기록된다.
추적한 스모크와 기준선은 `person-detection` Experiment에 모인다.
표시 이름이 둘 다 `run-001`이어도 서로 다른 Run이다.
[MLflow 기록 규격 4절](../../requirements/mlflow-tracking-spec.md#4-run-이름-규칙)

1. 로컬 `run.json`에서 `run_dir`과 `mlflow_run_id`를 읽는다.
2. 학습 호스트에서 MLflow를 연다. `person-detection`을 선택한다. [로컬 MLflow](http://127.0.0.1:5000)
3. 아래 검색식으로 목적과 경로를 거른다.
4. 찾은 Run의 Run ID가 `mlflow_run_id`와 같은지 대조한다.

| 찾을 Run | 검색식 |
|---|---|
| 추적한 스모크 전체 | `tags.purpose = 'smoke'` |
| 기준선 전체 | `tags.purpose = 'baseline'` |
| 스모크 한 건 | `tags.run_dir = 'outputs/smoke/run-<번호>'` |
| 기준선 한 건 | `tags.run_dir = 'outputs/runs/detect/run-<번호>'` |

| MLflow 화면 | 확인할 값 |
|---|---|
| Parameters | LibreYOLO 학습 인자. 예: `batch`, `epochs`, `lr0` |
| Model metrics | 에폭별 학습 지표. 예: `train/loss`, `val/mAP50` |
| System metrics | 실행 중 수집한 CPU·GPU 사용률과 메모리 사용량 |
| Tags | `purpose`, `run_dir`, `run_id`, `model`, `dataset` |
| Artifacts | `config.yaml`, `train_config.yaml`, `metrics.jsonl`, `best.pt` |

두 지표의 차이는 [MLflow 기록 규격 5.1절](../../requirements/mlflow-tracking-spec.md#51-params와-metrics)에 있다.

## 2026-12-06 검증 기록

아래 내용은 2026-12-06 검증 당시의 기록이다.
검증은 `lab`에서 수행했다.
실행명, 데이터셋 이름과 출처 태그는 [ADR-0004](../../../adr/adr-0004-short-run-dataset-names.md)를 따른다.
경로, Experiment 이름, Run ID, 수치는 당시 값이다.
당시 스모크는 `outputs/runs/detect/`와 `tracking=mlflow`를 기본으로 썼다.

### 작업 단위

| 단위 | 변경 | 확인 |
|---|---|---|
| W1 | 기본 MLflow experiment를 `person`으로 변경 | 추적 테스트 7개 통과 |
| W2 | 자동 번호와 지정 이름의 충돌 처리 | 전체 테스트 61개 통과 |
| W3 | 원본 폴더 이름과 DVC 해시 수집 | 전체 테스트 66개 통과 |
| W4 | 기본 데이터와 스모크 데이터를 새 이름으로 생성 | 전체 테스트 70개 통과. 기준 데이터와 YAML의 DVC 상태 일치 |
| W5 | 실제 학습, 스윕, 중단·재개 검증 | 아래 절차와 [설계 검증 기준](training-logging-design.md#2차-검증-기준) 참조 |
| W6 | 설계, MLflow 규격과 사용 안내 갱신 | 2차 검증 후 2026-12-06 발행. [학습 기록 설계 0.2.0](training-logging-design.md), [MLflow 기록 규격 0.3.0](../../requirements/mlflow-tracking-spec.md) |

### 데이터 생성과 확인

```bash
docker compose run --rm lab python scripts/data/build_coco.py name=person-v3
docker compose run --rm lab python scripts/data/build_coco.py name=person-v3-mini fraction=0.065
docker compose run --rm lab dvc add data/processed/person-v3 configs/data/person-v3.yaml
docker compose run --rm lab dvc status data/processed/person-v3.dvc configs/data/person-v3.yaml.dvc
```

기존 v2와 새 기준 데이터의 `metadata.yaml`에서 `summary` 전체가 일치했다.
기준 데이터의 train/val/test 이미지는 각각 60,326장, 12,928장, 12,927장이다.
mini는 각각 3,921장, 840장, 840장이다. 두 데이터의 `dataset_folder`도 일치했다.

### 통합 검증 절차

검증 전용 결과 루트를 사용한다.
아래 번호를 재현하려면 새 경로를 지정한다.

```bash
docker compose up -d mlflow
P=outputs/verification/naming-v2
docker compose run --rm lab python scripts/training/train.py experiment=smoke project="$P"
docker compose run --rm lab python scripts/training/train.py experiment=smoke project="$P"
docker compose run --rm lab python scripts/training/train.py experiment=smoke project="$P" name=baseline
docker compose run --rm lab python scripts/training/train.py experiment=smoke project="$P" name=baseline
docker compose run --rm lab python scripts/training/train.py -m experiment=smoke project="$P" train.batch=8,16
docker compose run --rm lab python scripts/training/train.py experiment=smoke project="$P" tracking=none
```

로컬 `run.json`의 UUID, 폴더 이름, 출처를 확인한다.
`mlflow_run_id`로 서버에서 같은 Run을 조회한다.
스윕은 작업별 설정과 `hydra_job_num`을 함께 확인한다.

### 통합 검증 결과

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

### 검증 실행 조회

2026-12-06 스모크 검증에서는 `project=outputs/verification/naming-v2`를 지정했다.
2026-12-07 기준 이 작업 공간에는 `outputs/verification/`과 `outputs/mlflow/`가 없다.
아래는 당시 기본 경로와 검증 경로를 함께 표시한 그림이다.

```text
outputs/
├── runs/detect/                     # 당시 기본 설정으로 학습할 때
│   ├── run-001/                     # 첫 자동 이름
│   └── run-002/                     # 다음 자동 이름
├── verification/naming-v2/          # 검증에서 지정한 결과 경로
│   ├── run-001/                     # 아래에서 확인할 실제 실행
│   ├── run-002/                     # 같은 조건으로 새로 시작한 실행
│   ├── baseline/                    # name=baseline
│   ├── baseline_2/                  # 같은 이름을 다시 지정한 실행
│   ├── run-003/                     # 스윕 작업 0
│   ├── run-004/                     # 스윕 작업 1
│   └── run-005/                     # tracking=none
├── sweeps/
│   └── 2026-12-06_06-30-21-751530/multirun.yaml  # 위 두 스윕 작업의 설정
└── mlflow/
    ├── mlflow.db                    # 실험, Run ID, 파라미터, 지표, 태그
    └── artifacts/                   # 서버에 올린 파일
```

#### 검증 폴더의 로컬 기록

아래 표의 경로는 검증 폴더 `outputs/verification/naming-v2/run-001/` 기준이다.
프로젝트 루트에서 다음 명령으로 실행 상태와 마지막 에폭의 지표를 읽었다.

```bash
R=outputs/verification/naming-v2/run-001
docker compose run --rm lab cat "$R/run.json"
docker compose run --rm lab tail -n 1 "$R/metrics.jsonl"
```

| 확인할 내용 | 실행 폴더 안의 파일 | 실제로 읽을 값 |
|---|---|---|
| 요청한 설정 | `config.yaml` | Hydra가 조합한 설정. 모델 `yolox-s`, 데이터 `person-v3-mini`, 배치 16, 이미지 크기 640, 1에폭 |
| 명령줄 변경 | `overrides.yaml` | `experiment=smoke`, `project=outputs/verification/naming-v2` |
| 적용된 학습 설정 | `train_config.initial.yaml`, `train_config.yaml` | 최초 시도는 `optimizer=sgd`, `lr0=0.01`. 재개 후에는 두 번째 파일에서 최신 시도의 설정을 확인한다. |
| 실행 상태와 오류 | `run.json`, `execution.log` | `execution.status=completed`. 데이터 검사와 실행 예외는 로그에서 확인한다. |
| 학습 진행 | `train.log`, `status.json` | `completed_epochs=1`, `best_epoch=1` |
| 에폭별 지표 | `metrics.jsonl` | 에폭 1의 `train/loss≈7.5177`, `metrics/mAP50≈0.3482`, `lr/group0≈0.0004` |
| 출력 가중치 | `weights/best.pt`, `weights/last.pt` | 검증 지표가 가장 좋은 체크포인트는 `best.pt`다. 학습 재개에는 `last.pt`를 쓴다. |

이 실행의 **입력 가중치**는 프로젝트 루트의 `weights/LibreYOLOXs.pt`다.
`run.json`의 `provenance.weights`에서 경로와 SHA-256을 확인한다.
재개 검증에 쓴 `resume-check/runs/baseline_2/`에서는 해당 폴더의 `weights/last.pt`를 읽었다.
그 폴더의 `run.json`에는 `resumes[0].start_epoch=2`가 남았다.

#### 검증 Run의 MLflow 기록

1. 로컬 `run.json`에서 `mlflow_run_id`를 읽는다. 이 실행의 값은 `9367cdd97a9d4b02bba2951af29cc027`이다.
2. 학습 호스트에서 MLflow를 연다. `person` 실험에서 `run-001`을 선택한다. [로컬 MLflow](http://127.0.0.1:5000)
3. 표시 이름이 겹치면 Run ID를 대조한다. 이 검증의 `run_dir` 태그는 `outputs/verification/naming-v2/run-001`이다. [검증 호스트의 실제 Run](http://127.0.0.1:5000/#/experiments/2/runs/9367cdd97a9d4b02bba2951af29cc027)

| MLflow 화면 | 이 Run에서 확인한 값 |
|---|---|
| Parameters | `batch=16`, `epochs=1`, `optimizer=sgd`, 설정한 학습률 `lr0=0.01` |
| Metrics | 에폭 1의 `lr/group0≈0.0004`, `train/loss≈7.5177`, `val/mAP50≈0.3482` |
| Tags | `dataset=person-v3-mini`, `dataset_hash=unknown`, 로컬 경로 `run_dir`와 프로젝트 UUID `run_id` |
| Artifacts | `config.yaml`, `train_config.yaml`, `metrics.jsonl`, `best.pt` |

`tracking=none`으로 학습한 `run-005`는 로컬 파일에서 확인한다.
이 실행의 `mlflow_run_id`는 `null`이다. [MLflow 기록 규격 0.3.0](../../requirements/mlflow-tracking-spec.md)

### 보완 검증

- **추적 데이터** — `tracked-source/`에서 `person-v3`로 학습을 시작했다. 로컬과 MLflow의 태그를 조회한 뒤 의도적으로 중단했다. 전체 데이터의 학습 성능은 측정하지 않았다.
- **재개** — 검증 루트의 `resume-check/`에 소량 데이터(`fraction=0.001`)를 따로 만들었다. CPU 학습을 첫 체크포인트 저장 후 중단했다. `baseline_2/`를 지정해 2번째 에폭을 마쳤다.
- **설계의 스윕 예시** — 같은 소량 데이터로 배치 16·32를 실행했다. 각 작업은 `sweep-16-32/` 아래에 독립된 폴더를 만들었다.
- **이전 폴더 재개** — `tests/scripts/test_train.py`에서 1차 형식의 이름으로 재개 경로와 MLflow ID를 검사했다. 기존 실험의 가중치와 기록은 읽고 쓰지 않았다.
