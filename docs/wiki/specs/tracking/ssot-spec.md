---
type: spec
version: "0.0.0-draft.11"
tags: [ssot, experiment-tracking, logging, lineage, reproducibility]
phase: [1, 2]
sources:
  - ../scripts/review/fiftyone/sync.py
  - ../docker/compose.fiftyone-val.yaml
  - ../scripts/review/fiftyone/validation.py
  - ../src/tracking/run_identity.py
  - ../src/tracking/run_archive.py
  - ../src/tracking/run_catalog.py
  - ../scripts/tracking/migrate_outputs.py
  - ../src/tracking/mlflow_views.py
  - ../scripts/tracking/sync_mlflow.py
  - wiki/specs/adr/adr-0014-task-first-experiments.md
  - wiki/specs/tracking/mlflow-tracking-spec.md
  - wiki/specs/training/training-logging-design.md
  - wiki/specs/data/dataset-identity.md
  - wiki/specs/data/dvc-tracking.md
  - wiki/specs/evaluation/evaluation-protocol.md
  - wiki/specs/evaluation/qualitative-evaluation.md
  - wiki/specs/evaluation/eval-inference-architecture.md
  - ../src/train/resume.py
  - ../src/tracking/session.py
  - ../src/tracking/train.py
  - ../src/tracking/rundir.py
  - ../src/tracking/progress.py
  - ../src/tracking/run_inputs.py
  - ../src/tracking/run_index.py
  - ../src/tracking/lineage.py
  - ../src/tracking/dataset_reports.py
  - ../src/tracking/eval.py
  - ../src/eval/pipeline.py
  - ../src/eval/comparison.py
  - ../src/eval/review_results.py
  - ../scripts/eval/index_runs.py
  - ../README.md
  - ../docker/compose.yaml
created: 2026-12-28
updated: 2027-01-01
---

# 실험 로그의 기준 원본과 복원 범위 (SSOT)

[MLflow](mlflow-tracking-spec.md#실행-로그와-연관-실행)에서 로그, 결과물과 연관 실행을 먼저 찾는다.
같은 실행의 값이 다르면 [정보별 기준 원본](#2-정보별-기준-원본)을 확인한다.
보고서가 사라지면 [재생성 범위](#4-색인과-보고서-재생성)를 먼저 확인한다.
기본 Compose에서 게시를 완료한 실행은 MLflow가 기준 원본이다.
작업 폴더의 파일명으로 같은 아티팩트를 연다.
게시되지 않은 실행의 원본은 작업 폴더에 있다.
정보마다 기준으로 삼는 기록을 하나씩 정한다.
이를 SSOT(Single Source of Truth)라고 한다.

예를 들어 평가 성능은 해당 실행의 `metrics.json`에서 읽는다.
시스템 자원 사용량은 MLflow에서 읽는다.
[실행 색인](../../../../outputs/workspace/detect/experiments.csv)은 두 기록을 찾는 데 쓴다.

## 1. 같은 실행인지 확인한다

검출 [실행](../../GLOSSARY.md#학습과-실험-기록)은 `outputs/workspace/detect/<timestamp>/`에 저장한다.
아래 파일명은 이 폴더를 기준으로 한다.
이전 형식은 색인의 `record` 열에서 실제 경로를 찾는다.
[실행별 위치](../../../../outputs/reports/index.md#실행별-위치)에서 같은 행의 시각과 모델명을 누른다.
시각은 `run.json`을 연다. 모델명 링크는 MLflow의 해당 Run을 연다.

| `experiments.csv` 열 | 기준과 용도 |
|---|---|
| `run_name`, `record` | 작업 폴더명과 색인 기준 상대 경로다 |
| `experiment_name` | 색인을 만들 때 서버에서 확인한 [실험명](mlflow-tracking-spec.md#3-experiment-이름-규칙)이다. 확인할 수 없으면 기록된 이름을 쓴다 |
| `recorded_experiment_name` | `run.json`에 남은 실험명이다. 이름을 바꾼 뒤에도 실행 당시 기록을 보존한다 |
| `mlflow_experiment_id`, `mlflow_run_id` | 실행 기록에서 읽은 실험 ID와 Run ID다 |
| `mlflow_run_name`, `mlflow_url` | 색인 갱신 시 서버에서 확인한 이름과 실행 주소다. 로컬 UUID, 종류, 실험 ID, Run ID와 작업 링크를 대조한다 |
| `fiftyone_search` | [저장 뷰 검색어](../../../../src/tracking/run_identity.py)다. 평가는 모델과 체크포인트, 비교는 두 입력을 A, B 순서로 표시한다 |

실험명은 바뀔 수 있다. 같은 실행인지는 ID로 확인한다.
기본 Compose에서 게시한 실행에 웹 링크를 표시한다.
서버를 조회할 수 없으면 웹 링크와 검색어를 비운다.
[val 자동 검수](../../../../README.md#val-평가와-비교-자동-연결)는 검증된 `full` 릴리스의 `val`을 대조한다.
과거 목록의 기준은 `outputs/fiftyone/val/history.json`이다.
선택과 연결 상태는 [MLflow 태그](mlflow-tracking-spec.md#fiftyone-연결-상태)에서 확인한다.
전체 가공본 모드는 `test`도 지원한다. 이때 `REVIEW_DATASET`으로 110 검수본을 고른다.
FiftyOne의 지표는 해당 MLflow Run에서 읽는다.
검수 사례는 `qualitative/cases.csv`의 이미지 순서로 표시한다.
완료 상태와 필수 파일 링크를 확인한다.
평가는 모델 역할과 고정 임계값도 확인한다.
val 모드에서는 연결한 비교의 검색어를 표시한다. 미선택 과거 평가는 출처만 확인한다.
실제 등록 여부는 [검수 앱](../evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)에서 확인한다.

**실행 간 연결 확인**

1. [실행 색인](../../../../outputs/workspace/detect/experiments.csv)에서 `kind`와 `splits`를 확인한다. `record`가 가리키는 `run.json`을 연다.
2. 로컬 실행 식별자(ID)는 `run_id`다. MLflow에서는 `mlflow.run_id`로 찾는다.
   색인의 열 이름은 `mlflow_run_id`다. 추적을 끈 실행에는 이 값이 없다.
3. 다음 표에서 출처를 찾는다. 실행 시각과 모델명은 검색에 쓴다.

| 찾을 대상 | 출발점과 기준 필드 | 색인에서 찾는 법 |
|---|---|---|
| 학습을 재개한 시도 | 학습의 `resumes[]` | 최초 학습과 같은 `run_id`를 쓴다 |
| 평가에 사용한 학습 | 평가의 `source_model.run_id` | `source_run_id`가 가리키는 학습을 찾는다. 외부 가중치에는 학습 ID가 없을 수 있다 |
| 재사용한 예측 | 평가의 `source_prediction_run_id` | 해당 값과 같은 `run_id`의 추론 또는 평가를 찾는다 |
| 비교에 사용한 두 평가 | 비교의 `source_models` 아래 `run_a`와 `run_b`의 `evaluation_run_id` | `eval_a`, `eval_b`를 각 평가의 `run_id`와 대조한다 |

[통합 색인](../../../../outputs/reports/lineage.md)은 학습·평가·비교만 연결한다.
[연결 코드](../../../../src/tracking/lineage.py)는 식별자가 없거나 중복되면 연결을 보류한다.
[식별 기준](../adr/adr-0014-task-first-experiments.md#결정)과 [예측 재사용](../evaluation/eval-inference-architecture.md#기존-예측-재사용)을 따른다.

## 2. 정보별 기준 원본

| 확인할 정보 | 기준 원본 | 대조할 기록과 범위 |
|---|---|---|
| 실행 결과와 실패 원인 | `run.json`의 `status`, 학습 시도별 `execution` | [실행 로그](../../../../src/tracking/session.py) `log.txt`에서 실패 단계를 찾는다. 학습기의 `status.json`은 학습 진입 전 실패를 담지 못한다 |
| 실행 설정과 변경 | `.hydra/config.yaml`, `.hydra/overrides.yaml` | 학습 연장 시 설정이 갱신된다. 변경 전후는 `resumes[].config_changes`에서 확인한다 |
| 학습기가 적용한 설정 | 최초 `train_config.initial.yaml`, 최근 `train_config.yaml` | [재개 검사](../../../../src/train/resume.py)와 MLflow의 변경 태그를 대조한다 |
| 에폭별 손실과 검증값 | `progress.json`의 해당 에폭 행 | [학습 지표 대응표](mlflow-tracking-spec.md#51-params와-metrics)로 같은 스텝을 찾는다. `summary.json`은 학습 요약이다 |
| 실행 당시 코드 | 학습 시도별 `provenance` 또는 실행의 `git_commit`, `git_dirty` | 작업 폴더에 변경이 있었으면 커밋만으로 코드를 확정할 수 없다 |
| 사용한 가중치 | 실제 체크포인트와 [기록한 해시](mlflow-tracking-spec.md#4-run-이름-규칙) | 재개는 `resumes[].checkpoint`를 본다. 평가는 `source_model`의 경로와 해시를 대조한다 |
| 사용한 데이터 | 실행의 `dataset_inputs`와 분할·라벨 해시 | [등록 목록](../../../../data/registry/datasets.yaml)에서 릴리스를 확인한다. 과거 입력은 [입력 색인](../../../../data/registry/run-inputs.csv)으로 대조한다 |
| 예측과 객체별 판정 | `predictions.json`, `matches.jsonl` | [검수 코드](../../../../src/eval/review_results.py)는 같은 분할의 정답과 예측을 연결한다. 이미지별 집계는 `per_image.csv`에 있다 |
| 독립 평가의 전체·조건별 지표 | `metrics.json`, `slices.csv` | [평가 코드](../../../../src/eval/pipeline.py)가 기록한 해시를 확인한다. 지연 시간은 `profiling/latency.json`에 있다 |
| 두 평가의 변화량 | 비교 실행의 `metrics.json`, `comparison.csv`, `slices_delta.csv` | [비교 규칙](../evaluation/evaluation-protocol.md#10-비교-규칙)에 따라 B에서 A를 뺀다. 조건별 변화는 양쪽에 조건별 결과가 있을 때만 계산한다 |
| 시스템 지표와 등록 모델 버전·별칭 | [MLflow 저장소](mlflow-tracking-spec.md#프로젝트-서버-설정) | 시스템 지표는 수집한 시각을 기준으로 본다. 등록 버전은 [내보낼 가중치](../evaluation/eval-inference-architecture.md#추론용-모델-내보내기)와 대조한다 |
| 수동 검수 태그와 저장 뷰 | [FiftyOne 등록본](../evaluation/qualitative-evaluation.md#fiftyone-저장-뷰) | 같은 분할을 읽어도 등록별로 검수 이력이 다르다. 등록 식별자를 대조한다 |

### 학습 목표가 50과 100으로 보이는 경우

[RF-DETR-S 학습 기록](../../../../outputs/workspace/detect/2026-12-10-07-08-43-000000/run.json)에서
최초 설정의 `epochs`는 50이다. 최근 설정은 100이다.
`resumes[0].config_changes`에서 `train.epochs`를 찾는다.
`from`이 50이고 `to`가 100이면 [학습을 연장](../training/training-logging-design.md#학습-연장)한 것이다.
최초 목표는 현재 MLflow 파라미터만으로 판단할 수 없다.

## 3. 값이 다를 때의 판단 순서

1. **측정 대상을 맞춘다.** 학습 중 검증과 독립 평가를 구분한다.
   학습은 같은 에폭을 고른다. 검증을 건너뛴 에폭은 검증값이 없다.
   [에폭 병합 코드](../../../../src/tracking/progress.py)는 같은 에폭의 값이 다르면 병합을 중단한다.
2. **평가 조건과 단위를 맞춘다.** 가중치, 분할, 정답 해시와 `protocol`을 대조한다.
   검증 분할의 [평균 정밀도](../../GLOSSARY.md#평가-지표) `coco.AP50`은 [MLflow의 `eval/val/AP50`](mlflow-tracking-spec.md#76-metrics)에 해당한다.
   예시 값 `0.6123`은 순위표에서 `61.23%`로 보인다. 비교표에서 평균 정밀도의 변화량은 퍼센트포인트(%p)다.
   오검출과 미검출 변화량은 건수다.
3. **파일을 검증한다.** `run.json`의 `metrics_sha256`과 `metrics.json`의 해시를 대조한다.
   [보고서 생성기](../../../../src/tracking/dataset_reports.py)는 해시가 있을 때 검사한다.
   [두 평가 비교](../../../../src/eval/comparison.py)는 해시가 없거나 다르면 중단한다.
   원본 해시가 맞지 않으면 지표 사용을 보류한다.
4. **실행 상태와 집계 여부를 구분한다.** 아래 표에서 누락 원인을 찾는다.

| 질문 | 확인할 값 | 판단 |
|---|---|---|
| 실행이 끝났는가? | `run.json`의 `status` | [학습 기록 2판](../../../../src/tracking/rundir.py)은 마지막 시도 결과를 쓴다. 시도의 `interrupted`는 실행에서 `cancelled`다 |
| 평가가 무효인가? | 로컬 `experiment_status`, MLflow 태그 `experiment.status` | 실행 색인은 `experiment_status=invalid`를 실행 상태보다 우선한다. [MLflow에 비교를 기록할 때](../../../../src/tracking/eval.py)는 연결된 평가의 서버 상태와 식별자도 검사한다 |
| 입력을 릴리스에 연결할 수 있는가? | `experiments.csv`의 `input_status` | `conflict`와 `unverified`는 순위와 비교 집계에서 제외한다. `legacy`는 외부 색인에 행이 없고 실행에 직접 연결한 입력도 없는 경우다 |
| 평가 지표를 집계할 수 있는가? | 데이터셋별 `summary.csv`의 `report_status` | 실행이 `completed`여도 지표 누락, 해시 또는 조건 불일치로 `unavailable`이 될 수 있다 |

[입력 확인 코드](../../../../src/tracking/run_inputs.py)는 과거 실행의 기록 해시와 MLflow 식별자를 대조한다.
`verified`는 입력이 연결됐다는 뜻이다.
과거 입력을 복원해도 분할 간 이미지가 겹치면 신규 릴리스에서 제외한다.
이때 `snapshot_verified=true`와 `status=conflict`가 함께 나타날 수 있다.
[과거 입력 색인](../../../../data/registry/run-inputs.csv)의 `reason` 열에서 사유를 확인한다.
[릴리스 연결 기준](mlflow-tracking-spec.md#검증된-릴리스의-입력)을 함께 본다.

예를 들어 `train_mix-legacy`의 과거 학습은 `status=completed`다.
당시 `detect-person-all-640`의 분할 간 이미지 중복으로 `input_status=conflict`가 남는다.
학습 가중치를 사용한 v2 평가의 입력 상태는 해당 평가 행에서 따로 확인한다.
[실행 색인](../../../../outputs/workspace/detect/experiments.csv)은 실행당 한 행이다.
입력 색인은 같은 실행도 시도와 역할에 따라 여러 행으로 나뉜다.

> [!warning] 서버에 연결할 수 없으면 무효 태그를 확인할 수 없다.
> 기본 작업 경로의 링크는 색인을 만들 때 서버 상태를 조회한다.
> 연결을 복구한 뒤 색인을 다시 만든다.
> 결과를 보고하기 전에 [평가 유효 상태](mlflow-tracking-spec.md#78-실패무효-run)를 확인한다.

**원본과 조회 결과가 다를 때**

- 로컬 실행 상태는 `run.json`에서 확인한다. MLflow의 상태는 서버에 기록된 결과다.
  예를 들어 로컬의 `completed`와 MLflow의 `FINISHED`는 모두 정상 종료를 뜻한다.
- 학습·평가 지표가 MLflow에서만 다르면 [2절](#2-정보별-기준-원본)의 검증된 MLflow 아티팩트 값을 쓴다.
  학습 지표가 빠졌다면 `log.txt`에서 [MLflow 기록 실패](../../../../src/tracking/train.py)를 찾는다.
- 원본이 유효하고 자동 보고서만 다르면 [4절](#4-색인과-보고서-재생성)을 따른다.
  색인 재생성은 MLflow 값이나 손상된 원본을 고치지 않는다.

## 4. 색인과 보고서 재생성

프로젝트 루트에서 실행한다. `.env`와 `lab` 이미지가 필요하다.
실행 폴더와 [과거 입력 색인](../../../../data/registry/run-inputs.csv)을 유지한다.
[실행 기록 저장 코드](../../../../src/tracking/rundir.py)는 `schema_version=2`일 때 색인을 갱신한다.
[게시 처리](../../../../src/tracking/mlflow_views.py) 후 웹 링크를 갱신한다.
수동 복원 명령은 [작업 링크 복원](../../../../scripts/eval/index_runs.py)을 먼저 실행한다.
이 단계는 기본 Compose 서버 `http://mlflow:5000`에 접속한다.
서버에 연결할 수 없으면 색인을 만들기 전에 중단한다.
먼저 서버의 상태 검사가 끝날 때까지 기다린다.

```bash
docker compose up -d --wait mlflow
docker compose run --rm lab python scripts/eval/index_runs.py
```

| 생성 위치 | 생성 파일 | 필요한 기록 |
|---|---|---|
| `outputs/workspace/detect/` | `experiments.csv` | 실행별 `run.json`, 입력 연결 정보와 MLflow 조회 결과 |
| `outputs/reports/` | `lineage.md`, `index.md` | 실행 간 참조, 실제 파일 경로와 집계 가능한 평가·비교 |
| `outputs/reports/` | `dataset-inputs.csv` | 검증된 평가·비교 입력이 있거나 기존 파일이 있을 때 갱신한다 |
| `outputs/reports/<dataset>/` | `summary.csv`, `leaderboard.md`, `comparison.md`, `metadata.md`, `.auto-index` | 평가·비교 지표와 조건별 결과. 지연 시간과 검수 자료는 있을 때 연결한다 |
| `outputs/reports/cross-dataset/` | `generalization.csv` | 모델, 가중치 해시, 분할과 평가 조건을 확인할 수 있는 평가 |

**완료 확인**

1. [실행 목록](../../../../outputs/workspace/detect/experiments.csv)에서 대상 `run_id`와 `record`를 확인한다.
2. [보고서 색인](../../../../outputs/reports/index.md)에서 데이터셋을 연다.
   대상 평가의 `report_status`와 [통합 색인](../../../../outputs/reports/lineage.md)의 연결을 확인한다.
3. 목록만 갱신되면 출력에서 `통합 실험 색인 갱신 실패`와 `데이터셋 보고서 갱신 실패`를 찾는다.
   [색인 갱신 코드](../../../../src/tracking/run_index.py)는 보고서 오류를 따로 기록한다.
   데이터셋 폴더가 비어 있지 않고 `.auto-index`가 없으면 갱신을 건너뛴다.

### MLflow 실행 링크 복원

[동기화 명령](mlflow-tracking-spec.md#기존-run-보완)은 서버에 이미 있는 Run을 보완한다.
기본 설정은 종료 시 로그와 결과표를 게시한다.
[게시 코드](../../../../src/tracking/run_archive.py)는 파일별 SHA-256을 대조한다.
파일 목록은 `vision-manifest.json`이다.
목록 해시는 Run의 `vision.manifest_sha256` 태그에 둔다.
확인한 파일만 작업 폴더에서 상대 링크로 교체한다.
`lab`은 원본을 읽기 전용으로 연결한다.
재개 전에는 학습 파일을 복사해 원본과 분리한다.

[복원 코드](../../../../src/tracking/run_catalog.py)는 활성 Run을 서버에서 조회한다.
`scripts/eval/index_runs.py`는 작업 링크도 복원한다.
원본과 충돌하는 작업 파일은 덮어쓰지 않는다.
이전 설치는 [경로 이관](../../../../README.md#실험-파일-저장과-복원)을 먼저 한다.
기본 작업 루트와 Compose 서버에서만 중복을 제거한다.
서버에 올리지 않은 파일과 가중치는 따로 보존한다.
자동 링크는 로컬 UUID와 MLflow ID로 다시 만든다.
서버를 잃으면 시스템 지표와 연구자의 Description은 이 명령으로 복원할 수 없다.

## 5. 별도 보존이 필요한 기록

| 대상 | 색인 재생성으로 복원할 수 없는 내용 |
|---|---|
| 미게시 작업 파일과 [입력 레지스트리](../data/dataset-identity.md) | 실행 당시 설정, 로그, 에폭 기록, 측정 시간, 입력 연결 근거 |
| 예측·평가 파일과 가중치 | [기존 예측 재평가](../evaluation/eval-inference-architecture.md#기존-예측-재사용)는 새 실행을 만든다. 원본 평가를 보존한다. 가중치는 DVC 추적 범위를 확인한다 |
| [DVC(Data Version Control) 추적 파일](../data/dvc-tracking.md#4-학습-기록과의-연결) | 해당 버전의 포인터와 캐시 또는 원격 데이터가 필요하다. [실행 기록](../../../../README.md#dvc-데이터-관리)은 추적 범위 밖이다 |
| [MLflow](../../../../docker/compose.yaml) | `outputs/mlflow/mlflow.db`의 시스템 지표와 등록 이력, `outputs/mlflow/artifacts/`의 업로드 파일 |
| [val 검수 이력](../../../../README.md#val-평가와-비교-자동-연결) | `fiftyone-manual-state` 볼륨에 등록본과 검수 태그를 보관한다. `history.json`은 선택 기준을 복구할 때 필요하다 |
| [직접 작성한 검토 기록](../evaluation/qualitative-evaluation.md#검토용-표-만들기) | `outputs/fiftyone/notes/<평가 UUID>.csv`를 별도 백업한다. MLflow의 선별 결과와 검수 DB에는 이 메모가 없다 |
| [전체 가공본 검수 이력](../../../../README.md#기존-v2-검수-이력) | `fiftyone-state` 볼륨의 수동 태그와 수정 내역. 기존 등록본이 누락되면 검수 데이터베이스 백업이 필요하다 |
| 연구자 기록 | `outputs/workspace/detect/EXPERIMENTS.md`가 없으면 제목과 링크만 만든다. 직접 쓴 메모와 별도 분석 파일은 재생성하지 않는다 |

> [!warning] `outputs/reports/` 전체를 삭제하지 않는다.
> 4절의 생성 파일과 별도 분석 자료가 같은 경로에 있다.
> 예를 들어 `e50-vs-e100-v2/batch.log`는 색인 명령으로 복원되지 않는다.

### val 검수 복구 순서

2026-12-31의 검수 백업은 `backup/fiftyone-val-20261231/`에 있다.
`manual-state.tar`에 `state/`가 들어 있다. 같은 폴더에 `history.json`이 있다.
복구 전에는 백업 시점 이후에 추가한 검수 기록을 확인한다.

1. [검수 모드](../../../../README.md#fiftyone에서-가공-데이터셋-살펴보기)를 확인한다.
   val과 수동 모드는 `/state`에 같은 볼륨을 연결한다.
2. 검수 앱을 중지한 상태에서 검수 DB와 `outputs/fiftyone/val/history.json`을 함께 복원한다.
   이 파일이 없으면 [첫 조회 성공 시점](../../../../scripts/review/fiftyone/sync.py)에 완료된 실행으로 과거 목록을 다시 만든다.
   이때 아직 등록하지 않은 신규 실행도 선택 대기로 바뀔 수 있다.
3. val 모드를 시작한다. [검증본 색인](../../../../scripts/review/fiftyone/validation.py)이 다시 생성되면
   `outputs/fiftyone/val/validation.json`의 UID, 검증본 이름과 뷰를 대조한다.
   각 Run의 선택과 연결 상태는 [MLflow 태그](mlflow-tracking-spec.md#fiftyone-연결-상태)에서 확인한다.
