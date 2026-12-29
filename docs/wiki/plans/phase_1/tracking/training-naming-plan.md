---
type: plan
version: "0.1.1"
status: 완료
tags: [training, mlflow, dvc, hydra]
phase: [1]
sources: ["wiki/specs/tracking/ssot-spec.md", "wiki/specs/adr/adr-0004-short-run-dataset-names.md", "wiki/specs/adr/adr-0006-mlflow-experiment-names.md", "wiki/specs/training/training-logging-design.md", "wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md", "wiki/GLOSSARY.md", "wiki/records/datasets/dataset-migration-results.md"]
created: 2026-12-06
updated: 2026-12-29
---

# 학습 이름 규칙 2차 구현과 검증

기존 학습을 찾으려면 [실행 색인](../../../../../outputs/workspace/detect/experiments.csv)에서 모델과 데이터셋을 고른다.
같은 모델이 여러 번 나오면 `run_id`로 구분한다.
데이터셋 이름이 바뀐 경우 [이전 이름 대응표](../../../records/datasets/dataset-migration-results.md)를 먼저 본다.
[실행 입력 조회](../../../../../README.md#데이터셋과-과거-실행-찾기)에서 `original_path`와 `current_path`를 대조한다.
번호로 폴더를 찾던 방식은 [2차 검증 이력](#2026-12-06-검증-기록)에 남겨 두었다.

> [!note] 갱신됨 (2026-12-29)
> 현재 경로와 [실험명](../../../specs/tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)을 조회 절차에 반영했다.
> 이전 실험명은 색인의 `recorded_experiment_name`에서 확인한다.

> [!note] 갱신됨 (2026-12-20)
> 이관 전 [ADR-0011](../../../specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md)의 번호와 현재 타임스탬프를 구분한다.
> 12월 6~7일의 검증 기록에는 당시 경로를 그대로 둔다.

## 실제 실행 기록 확인

학습·스모크·추론·평가·비교의 루트는 `outputs/workspace/detect/`다.
[실행명 규칙](../../../specs/tracking/mlflow-tracking-spec.md#4-run-이름-규칙)에 따라 한국 시각으로 폴더를 만든다.

### 로컬에서 설정과 가중치 확인

1. 자동 색인 `experiments.csv`에서 `kind`, `model`, `dataset`을 확인한다.
2. `run_name`으로 폴더를 찾는다. `record`는 색인에서 본 기록의 상대 경로다.
3. 학습은 `provenance.model`, 평가는 `model_id`를 확인한다.
   비교는 `source_models.run_a`와 `source_models.run_b`를 확인한다.

다음 명령은 기존 YOLOX-S 실행의 상태와 마지막 에폭을 읽는다.
프로젝트 루트에서 실행한다.
로컬에 이 실행이 없으면 `R`에 색인에서 찾은 학습 폴더를 넣는다.

```bash
R=outputs/workspace/detect/2026-12-08-15-11-23-000000
docker compose run --rm lab cat "$R/run.json"
docker compose run --rm lab tail -n 1 "$R/progress.json"
```

예시의 [마지막 행](../../../../../outputs/workspace/detect/2026-12-08-15-11-23-000000/progress.json)에는 `epoch=100`과 `best_epoch=90`이 있다.
학습은 100에폭에서 끝났고 검증 최고점은 90에폭이었다.

| 확인할 값 | 실행 폴더 안의 파일 |
|---|---|
| 최초 명령에서 바꾼 값 | `.hydra/overrides.yaml` |
| 연장 뒤의 목표 에폭 | `.hydra/config.yaml` |
| 학습기가 실제 적용한 최초 설정과 최근 설정 | `train_config.initial.yaml`과 `train_config.yaml` |

[평가용 최고점과 종료본](../baseline/baseline-spec.md#3-학습-조건과-평가용-가중치)을 구분한다.

<details>
<summary>스모크 파일 구성 이력 (2026-12-07)</summary>

아래 표는 2026-12-07에 확인한 `outputs/smoke/run-001/`의 기록이다.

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

</details>

### MLflow에서 같은 실행 확인

1. [실행별 위치](../../../../../outputs/reports/index.md#실행별-위치)에서 모델명 링크를 연다.
   [자동 색인](../../../specs/tracking/ssot-spec.md#1-같은-실행인지-확인한다)의 `mlflow_url`로도 연다.
2. MLflow에서 직접 찾을 때는 `experiment_name`과 `mlflow_run_name`을 쓴다.
   기존 혼합 학습 5건은 [train_mix-legacy](http://127.0.0.1:5000/#/experiments/9)에 있다.
   Run Name의 첫 공백 앞 시각은 폴더명과 같다.
3. MLflow Run ID와 `run.json`의 `mlflow.run_id`를 대조한다.
   로컬 UUID인 `run_id`는 `local.run_id` 태그와 대조한다.
4. `val/mAP50-95`는 학습 중 검증 지표다.
   [별도 평가 지표](../../../specs/tracking/mlflow-tracking-spec.md#76-metrics)는 `eval_<데이터셋 약칭>`에서 찾는다.

스모크는 로컬에만 기록한다. 단독 추론은 기본으로 `infer_<데이터셋 약칭>`에 기록한다.

## 2026-12-06 검증 기록

아래 내용은 2026-12-06 검증 당시의 기록이다.
검증은 `lab`에서 수행했다.
실행명, 데이터셋 이름과 출처 태그는 [ADR-0004](../../../specs/adr/adr-0004-short-run-dataset-names.md)를 따른다.
경로, Experiment 이름, Run ID, 수치는 당시 값이다.
당시 스모크는 `outputs/runs/detect/`와 `tracking=mlflow`를 기본으로 썼다.

### 작업 단위

| 단위 | 변경 | 확인 |
|---|---|---|
| W1 | 기본 MLflow experiment를 `person`으로 변경 | 추적 테스트 7개 통과 |
| W2 | 자동 번호와 지정 이름의 충돌 처리 | 전체 테스트 61개 통과 |
| W3 | 원본 폴더 이름과 DVC 해시 수집 | 전체 테스트 66개 통과 |
| W4 | 기본 데이터와 스모크 데이터를 새 이름으로 생성 | 전체 테스트 70개 통과. 기준 데이터와 YAML의 DVC 상태 일치 |
| W5 | 실제 학습, 스윕, 중단·재개 검증 | 아래 절차와 [설계 검증 기준](../../../specs/training/training-logging-design.md#2차-검증-기준) 참조 |
| W6 | 설계, MLflow 규격과 사용 안내 갱신 | 2차 검증 후 2026-12-06 발행. [학습 기록 설계 0.2.0](../../../specs/training/training-logging-design.md), [MLflow 기록 규격 0.3.0](../../../specs/tracking/mlflow-tracking-spec.md) |

### 데이터 생성과 확인

```bash
docker compose run --rm lab python scripts/data/build_coco.py name=person-v3
docker compose run --rm lab python scripts/data/build_coco.py name=person-v3-mini fraction=0.065
docker compose run --rm lab dvc add data/processed/full/person-v3 configs/data/person-v3.yaml
docker compose run --rm lab dvc status data/processed/full/person-v3.dvc configs/data/person-v3.yaml.dvc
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
이 실행의 `mlflow_run_id`는 `null`이다. [MLflow 기록 규격 0.3.0](../../../specs/tracking/mlflow-tracking-spec.md)

### 보완 검증

- **추적 데이터** — `tracked-source/`에서 `person-v3`로 학습을 시작했다. 로컬과 MLflow의 태그를 조회한 뒤 의도적으로 중단했다. 전체 데이터의 학습 성능은 측정하지 않았다.
- **재개** — 검증 루트의 `resume-check/`에 소량 데이터(`fraction=0.001`)를 따로 만들었다. CPU 학습을 첫 체크포인트 저장 후 중단했다. `baseline_2/`를 지정해 2번째 에폭을 마쳤다.
- **설계의 스윕 예시** — 같은 소량 데이터로 배치 16·32를 실행했다. 각 작업은 `sweep-16-32/` 아래에 독립된 폴더를 만들었다.
- **이전 폴더 재개** — `tests/scripts/test_train.py`에서 1차 형식의 이름으로 재개 경로와 MLflow ID를 검사했다. 기존 실험의 가중치와 기록은 읽고 쓰지 않았다.
