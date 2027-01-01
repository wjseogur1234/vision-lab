---
type: spec
version: "0.14.2"
tags: [mlflow, experiment-tracking, training, evaluation, spec]
phase: [1, 2]
sources: ["../docker/compose.fiftyone-val.yaml", "../scripts/review/fiftyone/sync.py", "../src/tracking/review_links.py", "wiki/specs/evaluation/qualitative-evaluation.md", "../configs/train/train.yaml", "../configs/eval/compare.yaml", "../configs/detection.yaml", "wiki/specs/adr/adr-0014-task-first-experiments.md", "../src/tracking/layout.py", "../scripts/tracking/rename_experiments.py", "../src/tracking/run_identity.py", "../src/tracking/run_index.py", "../src/tracking/run_archive.py", "../src/tracking/run_catalog.py", "../src/tracking/mlflow_views.py", "../scripts/tracking/sync_mlflow.py", "../src/workflows/detection.py", "../configs/infer/inference.yaml", "wiki/specs/adr/adr-0012-experiment-and-run-identity.md", "../src/tracking/train.py", "../src/tracking/eval.py", "wiki/records/libreyolo/libreyolo-mlflow.md", "wiki/specs/training/training-logging-design.md", "wiki/specs/adr/adr-0004-short-run-dataset-names.md", "wiki/specs/adr/adr-0006-mlflow-experiment-names.md", "wiki/specs/adr/adr-0009-experiment-classification-and-log-separation.md", "wiki/specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md", "wiki/specs/tracking/experiment-classification-log-design.md", "wiki/plans/phase_2/roadmap/phase2-plan.md", "wiki/specs/evaluation/evaluation-protocol.md", "wiki/GLOSSARY.md", "../src/utils/dataset_paths.py", "../scripts/eval/find_dataset_runs.py", "../data/registry/run-inputs.csv"]
created: 2026-11-29
updated: 2027-01-01
---

# MLflow 실험 기록 규격

[MLflow 실행 목록](../../../../README.md#mlflow에서-실행-찾기)에서 Run을 연다.
[실행 로그와 연관 실행](#실행-로그와-연관-실행)은 **Overview → Description**에서 찾는다.
값이 다르면 [정보별 기준 원본](ssot-spec.md#2-정보별-기준-원본)을 대조한다.
[실행 색인](../../plans/phase_1/tracking/training-naming-plan.md#실제-실행-기록-확인)에서 `mlflow_run_id`를 찾으면 같은 실행을 두 곳에서 대조할 수 있다.

| 확인할 일 | 먼저 볼 기록 |
|---|---|
| 실행이 어느 실험에 속하는가? | [실험명 생성 규칙](#3-experiment-이름-규칙)과 [실행명·ID](#4-run-이름-규칙) |
| 학습을 재개했는데 설정값이 그대로인가? | [변경 이력과 태그](#51-params와-metrics) · [재개 시 로거 동작](../training/training-logging-design.md#재개-시-로거-동작) |
| 학습한 모델을 어떤 조건에서 평가했는가? | [평가 실행](#7-평가-run)과 [모델 역할](../../GLOSSARY.md#모델-비교) |
| 두 모델의 차이를 어떻게 읽는가? | [비교 실행](#8-비교-run)의 두 입력과 변화량 |
| 예전 기록의 파일명이 왜 다른가? | [학습 기록 호환성](../training/training-logging-design.md#호환성-기준) |

## 1. 적용 범위

- `scripts/train/run_training.py`로 실행하는 모든 학습에 적용한다.
- 기본 학습과 `experiment=baseline`은 `tracking=mlflow`를 사용한다.
  `experiment=baseline`은 `aihub101-person-s2-location-v1`을 기본 100에폭 학습한다.
  결과는 `outputs/workspace/detect/<timestamp>/`에 저장한다.
- [P2 기준 가중치 생성](../../../../configs/train/experiment/p2_baseline.yaml)은 `experiment=p2_baseline`으로 실행한다.
  `<실행 폴더>/weights/initial.pt`에 0에폭 가중치를 저장한다. 기본 추적은 `none`이다.
- 스모크 학습은 [직접 생성한 표본](../../../../README.md#한-에폭으로-동작-확인)으로 1에폭 실행한다.
  `tracking=none`만 허용한다. MLflow를 켜면 학습 전에 중단한다.
  결과는 `outputs/workspace/detect/<timestamp>/`에 저장한다.
  [스모크 설정](../../../../configs/train/experiment/smoke.yaml) · [학습 시작 조건](../../../../src/train/pipeline.py)
- 신규 학습에서 `tracking=none`을 지정하면 로컬에만 기록한다.
  `run.json`의 `mlflow.run_id`는 `null`이다.
  [조회 예시](../../plans/phase_1/tracking/training-naming-plan.md#실제-실행-기록-확인)
- 재개는 기존 실행의 MLflow Run ID를 따른다.
- `scripts/eval/evaluate.py`의 평가 Run은 7절을 따른다(2026-12-11 추가).
- [단독 추론](../../../../configs/infer/inference.yaml)과 [비교](../../../../configs/eval/compare.yaml)도 기본으로 MLflow를 쓴다.
  추론·평가·비교는 `tracking.kind=none`으로 끈다.

## 2. 서버와 저장소

MLflow에서 experiment는 관련 run을 묶는다.
각 run은 파라미터, 지표, 태그를 기록한다.
설정 파일과 가중치는 artifact로 저장할 수 있다.
아래 서버 구성과 이름 규칙은 이 프로젝트에서 정한다. [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/)

### MLflow 서버 기본값

프로젝트가 쓰는 버전은 MLflow 3.18.0이다.
아래 경로는 빈 폴더에서 옵션 없이
`mlflow server`를 시작할 때 적용된다.
경로의 기준은 서버를 시작한 폴더다. [MLflow 서버 CLI](https://mlflow.org/docs/latest/api_reference/cli.html)

| 생성 조건 | 기본 경로 | 내용 |
|---|---|---|
| 새 서버 시작 | `./mlflow.db` | 실험, run ID, 파라미터, 지표, 태그를 담는 SQLite DB |
| run에 파일 업로드 | `./mlartifacts/` 아래 | 학습 코드나 로거가 등록한 파일 |

새 서버는 3.7.0부터 SQLite를 기본으로 쓴다.
기존 파일 저장소 `./mlruns/`가 있으면 계속 쓸 수 있다. [MLflow 저장소 변경 안내](https://mlflow.org/docs/latest/self-hosting/)

### 프로젝트 서버 설정

- `docker/compose.yaml`의 `mlflow` 서비스 1개가 SQLite DB에 쓴다.
- 학습 컨테이너는 `http://mlflow:5000`으로 기록을 보낸다.
- DB 파일은 `outputs/mlflow/mlflow.db`에 둔다.
- artifact는 `outputs/mlflow/artifacts/`에 둔다.
- 호스트 포트는 `127.0.0.1:5000`에만 연다. 원격 접속은 SSH 포트 포워딩을 쓴다.
- 서버 이미지의 `mlflow` 버전은 학습 컨테이너와 맞춘다.

> [!note] 0.3.0 발행
> 2026-12-06에 2차 검증을 근거로 발행했다. [학습 기록 설계 0.2.0 검증 결과](../training/training-logging-design.md#2차-검증-결과)
> 3절, 4절, 5.2절의 이름과 태그 규칙을 바꿨다. [ADR-0004](../adr/adr-0004-short-run-dataset-names.md)
> 최초 실행의 experiment와 표시 이름은 재개 시에도 유지한다.
> 이전 규칙: experiment `ped/aihub101/phase1`, 실행 폴더 `<모델>_<데이터셋>`, 반복 시 `-vN`.

> [!note] 갱신됨 (2026-12-20)
> [ADR-0009](../adr/adr-0009-experiment-classification-and-log-separation.md)와
> [ADR-0011](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md)은 도입 당시의 규칙이다.
> 현재 [실험명과 경로 생성 코드](../../../../src/tracking/layout.py)는 3~4절의 규칙을 적용한다.
> 구 통합 실험과 구 평가 실행은 정리했다.
> 기존 학습 5건의 이관 결과는 3절에 있다.

### 실행 로그와 연관 실행

기본 Compose에서 게시된 파일은 MLflow를 기준으로 읽는다.
[종료 시 검증과 복원](ssot-spec.md#mlflow-실행-링크-복원)을 따른다.
`outputs/workspace/detect/<timestamp>/`의 링크는 같은 원본을 연다.
학습 가중치와 로컬 전용 실행은 따로 보존한다.

[종료 처리](../../../../src/tracking/mlflow_views.py)는 파일 로그를 닫은 뒤 실행된다.
MLflow 3.18의 기본 Run, 태그, 아티팩트와 실험 비교 화면을 쓴다.
설명이 접혀 있으면 **Show more**를 누른다.

| 확인할 일 | 화면에서 여는 항목 |
|---|---|
| 여러 실험을 한 표에서 비교 | **전체 실행**. 실험이 하나면 해당 실험을 연다 |
| 실패 원인 확인 | **실행 로그**의 `log.txt`와 **실행 정보**의 `run.json`. 보조 작업자 로그는 **Artifacts**의 `log-rankNNN.txt` |
| 학습 결과와 평가 연결 | 학습의 **후속**에서 평가를 연다. 평가의 **입력**에서 학습으로 돌아간다 |
| 예측 재사용 확인 | 평가의 **입력 (예측)**에서 원본 추론 또는 평가를 연다 |
| 비교 입력 확인 | **입력 (A)**와 **입력 (B)**에서 두 평가를 연다. 각 평가에는 **후속 (A)** 또는 **후속 (B)**가 보인다 |
| 이미지 검수 | **FiftyOne**에서 전체·TP·FP·FN, 유형별 정성 사례 또는 비교의 개선·악화 사례를 연다 |
| 전체 결과 파일 확인 | **결과물**에서 **Artifacts**를 연다. 지표 추이는 **Metrics**에서 확인한다 |

- [단독 추론](../../../../src/workflows/detection.py)은 별도 `infer` Run을 쓴다.
  Dataset과 등록된 모델을 연결한다. `infer/*` 지표와 `predictions.json`을 남긴다.
  평가 내부 추론은 같은 `eval` Run에 기록한다.
- 연결은 같은 실행 루트에 있는 스키마 2의 UUID를 따른다.
  원본 학습은 `source_model.run_id` 또는 `source_run_id`로 찾는다.
  예측은 `source_prediction_run_id`, 비교는 양쪽 `evaluation_run_id`로 찾는다.
  MLflow ID가 있으면 그 값도 대조한다. 비교의 입력 두 개를 모두 유지한다.
- [검수 앱](../../../../scripts/review/fiftyone/results.py)이 뷰를 저장한 뒤 해당 Run의 첫 줄에 링크를 추가한다.
  원본 실행 ID와 상태를 대조한다. [공개 주소](../../../../.env.example)는 검수 앱 시작 시 적용한다.
  메모만 있고 자동 구간이 없으면 [기존 Run 보완](#기존-run-보완)을 실행한다.
  실행 중인 앱이 다시 조회한다. [조회 주기](../../../../.env.example)의 기본값은 15초다.
  [점수 메뉴](../evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)는 같은 Run의 지표를 읽는다.
  평가는 전체 분할, 비교는 B − A를 표시한다.
- **Vision Lab**부터 구분선까지는 자동 갱신한다.
  연구 메모와 무효 사유는 구분선 아래에 둔다.
  긴 연결 목록은 `related.md`에 저장한다.
- `tracking.log_artifacts=false`면 파일 업로드를 건너뛴다.
  이미 올라간 파일은 삭제하지 않는다.
  종료 전 로그는 로컬 실행 폴더에서 확인한다.
  학습 준비, 평가용 추론, 비교 중 실패해도 실행 기록이 있으면 실패 Run을 남긴다.
  서버에 연결할 수 없거나 로컬 실행 기록이 없으면 전송할 수 없다.
  MLflow ID가 없는 과거 실행은 동기화 대상에서 빠진다.

#### 기존 Run 보완

[동기화 명령](../../../../scripts/tracking/sync_mlflow.py)은 기본으로 변경 예정 건수만 출력한다.
기본 경로는 `outputs/workspace/detect`, 서버는 `http://mlflow:5000`이다.
다른 경로와 서버는 `--root`, `--uri`로 지정한다.

```bash
docker compose run --rm lab python scripts/tracking/sync_mlflow.py
docker compose run --rm lab python scripts/tracking/sync_mlflow.py --apply
```

`--apply`는 누락된 파일과 변경된 자동 링크를 반영한다.
새 Run은 만들지 않는다. 기존 지표와 파라미터는 유지한다.
새 실험의 첫 실행이 끝나면 기존 Run의 **전체 실행** 주소도 갱신한다.
종료 처리에서 전송 오류가 나면 로컬 로그를 보존한다.
서버와 실행 ID를 확인한 뒤 동기화 명령을 다시 실행한다.

### FiftyOne 연결 상태

[val 자동 검수](../../../../README.md#val-평가와-비교-자동-연결)에서 Run의 **Tags**를 확인한다.
과거 실행은 원하는 평가 또는 비교에만 `fiftyone.review`를 추가한다.
값을 `true`로 저장하면 다음 조회부터 [검수 조건](../evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)을 검사한다.
새로 완료한 val 평가와 비교에는 이 태그가 필요 없다.
비교만 선택하면 미선택 과거 평가의 예측은 가져오지 않는다.

| `fiftyone.status` | 의미 | 다음 확인 |
|---|---|---|
| `pending_selection` | 처음 조회할 때 이미 완료한 실행 | 등록할 Run에만 선택 태그를 추가한다 |
| `linked` | 검증을 마치고 저장 뷰를 연결했다 | **Description → FiftyOne**의 판정 또는 사례를 연다 |
| `waiting` | 비교 원본 평가가 준비되지 않았다 | 양쪽 평가의 게시 상태와 파일을 확인한다 |
| `excluded` | 검수 조건 밖이거나 표시할 사례가 없다 | 분할, 고정 조건, 게시 목록의 기본 파일과 비교 순위를 확인한다 |
| `error` | 동기화 도중 오류가 발생했다 | `docker compose logs fiftyone`에서 Run ID를 찾는다. 60초 후부터 다시 시도한다 |

[게시 목록 검사](../../../../src/tracking/run_catalog.py)에서 평가의 기본 파일은
`predictions.json`, `matches.jsonl`, `metrics.json`이다.
비교의 기본 파일은 `comparison.csv`다. 목록에 빠지면 `excluded`가 된다.
이 단계를 통과한 평가도 [val 검사](../../../../scripts/review/fiftyone/results.py)에서
`per_image.csv`나 `per_image_sha256`이 없으면 `error`가 된다.
[동기화 작업](../../../../scripts/review/fiftyone/sync.py)은 다른 Run을 계속 처리한다.

[연결 코드](../../../../src/tracking/review_links.py)는 서버의 Run ID와 상태를 확인한다.
자동 설명에서 FiftyOne 안내나 링크만 바꾼다.
다른 실행 링크와 사용자가 적은 메모는 보존한다.
[동기화 작업](../../../../scripts/review/fiftyone/sync.py)은 학습 Run과 평가 수치를 수정하지 않는다.
공개 주소가 바뀌면 실행 중인 컨테이너에 새 설정을 적용한다.

## 3. Experiment 이름 규칙

[Experiments](http://127.0.0.1:5000/#/experiments)에서 `<작업>_<데이터셋 약칭>`을 찾는다.
기본 설정에서는 같은 작업과 같은 데이터셋 릴리스의 Run을 한 그룹에 모은다.
작업이나 릴리스가 바뀌면 해당 그룹을 찾는다. 그룹이 없을 때만 만든다.
[ADR-0014](../adr/adr-0014-task-first-experiments.md)에 결정 이유를 기록했다.

| ID | 이름 | 데이터셋 | 이관한 Run 수 |
|---|---|---|---:|
| 9 | `train_mix-legacy` | `detect-person-all-640` | 5 |
| 10 | `eval_mix-f1` | `multisource-person-long640-filtered-s2-v1` | 16 |
| 11 | `compare_mix-f1` | `multisource-person-long640-filtered-s2-v1` | 11 |
| 12 | `eval_110-f1` | `aihub110-person-100k-long640-filtered-s2-v1` | 16 |
| 13 | `compare_110-f1` | `aihub110-person-100k-long640-filtered-s2-v1` | 11 |

1. `experiment_name`과 `tracking.experiment` 순서로 수동 지정값을 확인한다.
2. 지정값이 없으면 [공통 생성 함수](../../../../src/tracking/layout.py)를 쓴다.
   작업은 `train`, `infer`, `eval`, `compare`다. `smoke`는 로컬 전용이다.
3. [등록 목록](../../../../data/registry/datasets.yaml)의 검증된 이전 이름도 같은 약칭으로 찾는다.
   `f1`은 filtered 2분할 v1이다. `r1`과 `r2`는 reviewed 2분할 v1과 v2다.
   약칭이 없으면 전체 이름을 소문자로 바꾸고 공백과 밑줄을 하이픈으로 바꾼다.
   다른 데이터셋에 예약된 실험명은 사용할 수 없다.

예를 들어 `110-f1`은 화면에 쓰는 약칭이다.
데이터셋 이름은 학습의 [`data`](../../../../configs/train/train.yaml), 추론·평가의 [`dataset`](../../../../configs/detection.yaml), 비교의 [`dataset.ref`](../../../../configs/eval/compare.yaml)에 지정한다.
`aihub110-person-100k-long640-filtered-s2-v1`과 등록된 이전 이름
`detect-person-110-100k-640-2split-v2`의 평가는 모두 `eval_110-f1`에 들어간다.
검수한 `aihub110-person-100k-long640-reviewed-s2-v1`의 평가 그룹은 `eval_110-r1`이다.

[공통 로거](../../../../src/tracking/common.py)는 실험에 `kind`를 기록한다.
약칭이 있으면 `dataset.alias`와 `dataset.name`을 추가한다.
등록된 릴리스에는 출처·버전·분할과 해당하는 경우 변형·해상도를 기록한다.
빈 Default 실험은 유지한다. 실험 자체의 버전 번호는 붙이지 않는다.

`tracking.experiment_objective`는 Run 태그 `experiment.objective`에 기록한다.
모델·에폭·배치·시드·평가 조건은 그룹을 나누지 않는다.
[직접 비교 조건](../evaluation/evaluation-protocol.md#10-비교-규칙)은 별도로 확인한다.
예를 들어 [RF-DETR-S 50·100에폭](experiment-classification-log-design.md#rf-detr-s-50에폭과-100에폭-비교)은 같은 평가 그룹에 있다.
두 평가의 차이는 별도 비교 그룹에 기록한다.
학습 중 검증과 학습 재개는 기존 학습 Run에 기록한다.
기존 예측을 재사용한 평가도 새 평가 Run으로 기록한다.

### 기존 그룹 이름 이관 (2026-12-29)

이전 설치는 새 실행을 시작하기 전에 [이관 명령](../../../../scripts/tracking/rename_experiments.py)을 실행한다.
서버가 준비되면 `--apply` 없이 대상과 태그 수를 확인한다.
이전 이름과 새 이름이 모두 있으면 중단한다.

```bash
docker compose up -d --wait mlflow
docker compose run --rm lab python scripts/tracking/rename_experiments.py
```

대상이 맞으면 변경을 적용하고 [색인](ssot-spec.md#4-색인과-보고서-재생성)을 다시 만든다.

```bash
docker compose run --rm lab python scripts/tracking/rename_experiments.py --apply
docker compose run --rm lab python scripts/eval/index_runs.py
```

기존 실험의 이름과 데이터셋 태그, Run의 `experiment.name` 태그를 갱신한다.
실험 ID, Run ID, 실행명, 지표와 아티팩트 경로는 유지한다.
[자동 색인](../../../../src/tracking/run_index.py)의 `experiment_name`은 서버에서 확인한 현재 이름이다.
서버 조회가 안 되면 기록된 이름을 쓴다. `recorded_experiment_name`은 원본 `run.json`의 이름이다.

### 기존 학습 이관 (2026-12-20)

- ID 4~8의 학습을 `detect-person-all-640_baseline`(ID 9)으로 통합했다.
- 기존 이름과 ID는 각 `run.json`의 `previous_experiment`에 남겼다. 이관 전 설정은 `.hydra/config.pre-grouping.yaml`이다.
- 같은 train·val 입력을 두 데이터셋 참조로 통합했다. 각 Run의 입력 연결은 두 개씩 유지한다.
- 로컬 UUID, MLflow Run ID, 실행 시각, 지표와 학습 파라미터를 보존했다.
- [실험 비교 기록](../../records/experiments/baseline-evaluation-report.md#비교-기준)에서 학습과 후속 평가의 데이터셋을 확인한다.

[실험 9](http://127.0.0.1:5000/#/experiments/9)의 학습 5건을
[로컬 학습 기록](../../records/experiments/baseline-comparison-e50.md#실행과-가중치-찾기)과 대조했다.

| 확인 항목 | 이관한 학습 5건 | 현재 로거로 시작한 학습 |
|---|---|---|
| MLflow `epochs` | 모두 100. 최초 학습 목표는 50 | 시작 시 기록한 값. 재개 시 변경값은 태그에 기록 |
| MLflow `train_config.yaml` | 100에폭 설정 | 최근 설정을 게시하고 최초 설정도 별도로 보존 |
| MLflow의 Hydra 설정 (2026-12-21 정리 후) | 최상위 `config.yaml`, `overrides.yaml`, `config.pre-grouping.yaml` | `log_config`가 켜져 있으면 최상위 `config.yaml` |
| 실행 정보와 곡선 | `run.json`과 `figures/` | 정상 종료 후 `run.json`과 생성된 학습 곡선을 올린다 |
| 학습 최고점 | [DVC 복원 확인](../data/dvc-tracking.md#12-100에폭-최고점-복원) 후 MLflow 사본 제거 | 기본 업로드 해제. [5.3절](#53-artifacts) 참조 |

5건 모두 로컬 `train_config.initial.yaml`의 `epochs`는 50이다.
`train_config.yaml`에는 100이 기록됐다.
[연장 이력](../training/training-logging-design.md#학습-연장)은 `resume.1.train.epochs=50→100`으로 확인한다.
평가용 [첫 50에폭 최고점](../../records/experiments/baseline-evaluation-report.md#평가에-사용할-체크포인트)은
모델 레지스트리에서 지정한 `weights/best-epoch-0050.pt`를 사용한다.

## 4. Run 이름 규칙

모든 실행을 `outputs/workspace/<task>/YYYY-MM-DD-HH-MM-SS-ffffff/`에 둔다.
`Asia/Seoul`의 시작 시각을 사용하고, 같은 경로가 있으면 다음 마이크로초를 확보한다.
과거 기록에는 초까지만 있어 `000000`을 붙이고 `time_precision=seconds`로 표시했다.
MLflow Runs 표의 Run Name은 마이크로초까지 포함한 실행 폴더명 다음에 모델 키를 표시한다.
평가 체크포인트 구분을 유지하고 모델 ID의 점은 하이픈으로 바꾼다.

| 종류 | Run Name 예시 |
|---|---|
| 학습 | `2026-12-08-15-11-23-000000 yolox-s-ac01bdb4` |
| 독립 평가 | `2026-12-23-14-00-50-718733 yolox-s-ac01bdb4-best100` |
| 비교 | `2026-12-23-14-05-48-944888 yolox-s-ac01bdb4-best vs yolox-s-ac01bdb4-best100` |

학습의 여덟 글자는 로컬 실행 UUID의 앞부분이다. 비교 순서는 A, B다.
첫 공백 앞의 값은 `local.run_dir`의 마지막 폴더명과 일치한다.
[공통 표시 규칙](../../../../src/tracking/run_identity.py)은 검수 앱과 색인에도 적용한다.
기존 `run.json`의 `mlflow_run_name`은 당시 이름을 보존한다.
[실행 색인](ssot-spec.md#1-같은-실행인지-확인한다)의 `mlflow_run_name`에서 서버 조회 시점의 이름을 찾는다.

기본 Compose에서 `sync_mlflow.py`로 경로 태그 변경 수를 미리 확인한다.
`--apply`는 검증한 실행의 `local.run_dir`과 `run_dir` 태그를 확인한다.
값이 `outputs/runs/detect/<시각>`과 일치할 때만 `outputs/workspace/detect/<시각>`으로 바꾼다.
사용자 지정 경로, 실행 당시의 파라미터와 원본 파일은 경로 이관을 위해 수정하지 않는다.

로컬 `run_name`은 전체 타임스탬프를 유지한다. [FiftyOne 저장 뷰](../evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)는 모델명과 체크포인트로 찾는다.
실행 당시 실험명은 `run.json`에서 확인한다. 현재 이름은 MLflow에서 확인한다.
로컬 UUID는 `run_id`, MLflow ID는 `mlflow.run_id`다.

| 실행 종류 | 저장 내용 |
|---|---|
| `train` | `progress.json`에 에폭당 한 줄의 JSON으로 `train_*`와 실제 검증 에폭의 `val_*`를 기록한다. 가중치는 `weights/`에 둔다. |
| `eval` | `metrics.json` 한 개와 `predictions.json`, `matches.jsonl`, 이미지·조건별 CSV와 그래프를 저장한다. |
| `infer` | `predictions.json`에 예측을 저장한다. 이 예측을 평가할 때는 새 실행을 만들고 `source_prediction_run_id`를 남긴다. |
| `compare` | 검증된 두 `eval`을 참조한다. MLflow에는 `delta/` 지표와 두 실행의 ID를 남긴다. |
| `smoke` | 검증용 학습 실행으로 분류한다. MLflow에 등록하지 않는다. |

설정은 `.hydra/`, 상태·출처는 `run.json`, 실행 로그는 `log.txt`에서 읽는다.
`kind`는 실행의 목적이고 `splits`는 실제 데이터 분할이다. 학습 중 검증을 위한 별도 실행은 없다.
학습 재개는 원래 실행과 ID를 유지한다. 실행 목록 `experiments.csv`는 자동 갱신하고
`EXPERIMENTS.md`는 연구자가 직접 편집한다.

[폴더 배정](../../../../src/tracking/layout.py) · [실행 색인](../../../../src/tracking/run_index.py)

`run.json` 2판은 `dataset.dvc`에 포인터 경로, 해시와 해당 Git 리비전을 기록한다.
이미지를 공유하는 v2 데이터는 `dataset.dvc.images`로 원본 포인터를 함께 기록한다.
로컬에만 변경된 포인터는 Git 리비전을 비워 둔다.
`source_model`은 실제 가중치 경로와 전체 SHA-256, 원본 학습 UUID를 기록한다.
외부 모델과 스텝을 알 수 없는 학습 기록에는 해당 값이 `null`이다.
모델별 성능을 비교하기 전에 `protocol`과 데이터 버전을 대조한다.

### 재개

[재개 명령과 검사 조건](../training/training-logging-design.md#재개-설정-이력)을 먼저 확인한다.
학습 Run ID로 작업 링크를 복원할 수 있다. `weights/last.pt`는 따로 필요하다.

| 확인할 내용 | `run.json`에서 읽을 값 |
|---|---|
| 같은 MLflow 실행을 이어가는가? | `mlflow.run_id`가 있으면 해당 실행에 이어 쓴다. `null`이면 로컬에만 기록한다 |
| 어떤 가중치에서 이어갔는가? | `resumes[].checkpoint`에서 경로와 SHA-256을 읽는다 |

중단한 학습에는 `weights/last.pt`를 쓴다.
완료한 학습의 목표를 늘리면 [연장 직전 종료본](../training/training-logging-design.md#학습-연장)을 보존한다.

## 5. 필수 기록 항목

### 5.1 Params와 Metrics

Hydra 설정과 학습 파라미터, 학습 에폭을 MLflow에 기록한다. 재개 시 변경값은 tag에 남긴다.
측정 지표는 MLflow에서 비교하고 로컬 `progress.json`에서 에폭별 값을 대조한다.

| 측정값 | 로컬 | MLflow |
|---|---|---|
| 손실 | `train_loss` | `train/loss` |
| 학습률 | `learning_rate_group0` 등 | `lr/group0` 등 |
| 검증 평균 정밀도 | `val_map50_95` | `val/mAP50-95` |
| 검증 평균 재현율 | `val_ar100` | `val/AR100` |

예를 들어 로컬 `val_map50_95`를 대조할 때는 MLflow에서 `val/mAP50-95`를 고른다.
같은 실행의 같은 에폭을 비교한다.
검증을 건너뛴 에폭에는 [검증값이 기록되지 않는다](../../records/libreyolo/libreyolo-metrics.md#1-기록-위치와-이름).

학습용 COCO 호환 키는 같은 에폭의 기준값이 일치할 때만 제거한다.
`AR_max_det`는 `max_det=100`이고 `AR100`과 같은 경우에만 생략한다.
평가의 고정 임계값 정밀도와 재현율은 유지한다. 시스템 지표는 별도 시간축으로 보존한다.

### 5.2 필수 Tags

| tag | 값 예 | 출처 |
|---|---|---|
| `git_commit` | 학습 시점의 전체 Git SHA | `tracking.provenance` |
| `git_branch` | `refactor/hydra-config` | `tracking.provenance` |
| `git_dirty` | `true`, `false`, `unknown` | `tracking.provenance` |
| `dataset` | `detect-person-all-640` | `tracking.provenance` (`metadata.yaml`의 `name`) |
| `dataset_source` | 혼합 640의 101·110 원본 폴더 이름 | `tracking.provenance` (`metadata.yaml`의 `dataset_folder`) |
| `dataset_hash` | `8ed478d6be04` (과거 혼합 640), `269afce45384` (full 이관 후) | 가공 데이터 DVC 포인터의 `outs[0].md5` 앞 12자리. 예외는 아래 참조 |
| `split_hash` | 분할 파일 SHA-256의 앞 12자리 | `tracking.provenance` |
| `model` | `yolox-s` | `scripts/train/run_training.py` (`model.id`) |
| `purpose` | `manual`(기본), `baseline` 등 | 학습 설정의 `purpose`. 스모크 학습은 로컬 전용이다 |
| `run_id` | 프로젝트 Run UUID | `run.json` |
| `run_dir` | `outputs/workspace/detect/2026-12-08-15-11-23-000000` | 저장소 루트 기준 실행 경로 |

- Git에 수정된 파일이 있어도 학습을 계속한다. `git_dirty=true`로 기록한다.
- Git 정보나 분할 해시를 읽을 수 없으면 해당 값은 `unknown`이다.
- `dataset_source`는 원본 폴더 이름을 그대로 쓴다. 원본이 여러 개면 `,`로 잇는다.
- 포인터 없는 2분할은 라벨과 대응표로 해시를 계산한다. [산출 규칙](../data/dvc-tracking.md#4-학습-기록과의-연결)을 따른다.
- 평가 Run의 값은 7.2절, 확장 태그는 7.3절에 있다.

#### 검증된 릴리스의 입력

[입력 연결 코드](../../../../src/data/execution.py)는 원본과 전체 지문을 대조한다.
신규 Run의 `dataset_inputs`에 역할별 입력을 둔다.
[태그 생성기](../../../../src/tracking/common.py)는 아래 접두사를 쓴다.

| 용도 | Run 태그 접두사 | 분할 |
|---|---|---|
| 학습 | `train_data.` | train |
| 학습 중 검증 | `validation_data.` | val |
| 별도 평가 | `eval_data.` | val 또는 test |

`uid`, `release_key`, `dataset_digest`를 조회한다.
분할안은 `split_id`, 사용 분할은 `split`이다.
`split_digest`는 사용한 데이터의 구성 해시다.
`input_digest`에는 COCO ID와 클래스 매핑도 들어간다.
MLflow의 입력 태그에는 `dataset.`을 붙인다.
`context`는 사용 목적을 나타낸다.

이전 실행은 [입력 색인](../../../../data/registry/run-inputs.csv)으로 찾는다.
원래 Run ID와 아티팩트 주소를 보존한다.
재개 시도와 비교의 양쪽 입력을 구분한다.
`snapshot_verified`는 원본 복원 여부다.
`status`는 현재 릴리스와의 연결 판정이다.
중복 이미지가 분할을 넘으면 새 키를 비워 둔다.
[조회 도구](../../../../scripts/eval/find_dataset_runs.py)로 사유를 확인한다.

기존 혼합 학습 5건의 원래 파일 주소에는 `full/`이 없다.
[경로 해석기](../../../../src/utils/dataset_paths.py)가 로컬 파일 주소와 상대 경로를 해석한다.
새 입력은 실제 데이터셋 경로로 기록한다.
2026-12-30에 MLflow Dataset Source를 `file:///app/data/processed/raw/<실제 폴더>`로 변경했다.
Run의 `dataset.path`, `dataset.dvc_path`와 평가의 `dataset.annotation_file`은 현재 위치다.
`dataset.previous_name`과 `dataset.previous_path`는 이전 이름과 새 루트 아래의 별칭을 표시한다.
기존 `eval.annotation_file`과 `dvc.metadata_path`도 `raw/`로 옮겼다. 이전 커밋에서 포인터를 조회할 때는 당시 경로를 쓴다.
이전 `run.json`의 실험명과 화면 이름이 다르면 MLflow Run ID로 대조한다.
기존 모델 지표는 데이터셋 표시 이름만 변경했다. 값, 시각, 스텝과 데이터 지문을 유지했다.
외부 도구에서는 [조회 명령](../../../../README.md#데이터셋과-과거-실행-찾기)의 `current_path`를 연다.
실제 폴더가 없으면 이 값은 `null`이다.

### 5.3 Artifacts

아래 표는 [현재 학습 로거](../../../../src/tracking/train.py#L95)의 업로드 경로다.
[이관한 학습 5건](#기존-학습-이관-2026-12-20)의 경로는 3절에서 확인한다.
`tracking.log_artifacts=true`일 때 아래 규칙을 적용한다.
[학습 설정](../../../../configs/train/tracking/mlflow.yaml)에서 `log_artifacts`와 `log_config`는 기본 `true`다.
`log_checkpoints`는 기본 `false`다. 신규 학습과 재개 모두 해당 호출에서
`tracking.log_checkpoints=true`를 지정한 경우에만 `best.pt`를 추가로 올린다.
이전 설정에 저장된 `true`는 재개할 때 자동으로 적용하지 않는다.

| MLflow에서 할 일 | 적용 범위 |
|---|---|
| 실행 비교 | 실험·태그 검색, 학습·검증 지표, 시스템 사용량, 평가와 두 모델의 지표 차이를 조회한다 |
| 아티팩트 조회·다운로드 | 업로드한 설정, 실행 정보, 진행 이력, 곡선과 평가 요약을 조회한다 |
| 모델 버전과 별칭 조회 | `person-detector`의 버전과 원본 경로·해시를 확인한다. [모델 내보내기](../evaluation/eval-inference-architecture.md#추론용-모델-내보내기)에는 로컬 파일과 학습 기록이 필요하다 |
| 가중치 다운로드 | 기존 학습 5건의 Artifacts 탭에는 `.pt` 사본이 없다. [전체 최고점](../data/dvc-tracking.md#12-100에폭-최고점-복원)은 DVC에서 복원한다 |

자동 모델 버전 등록은 `register_model=false`로 유지한다. 서빙은 보류했다.

| MLflow 파일 | 내용 | 신규 학습 | 재개 | 추가 조건 |
|---|---|---|---|---|
| `config.yaml` | 참조를 해석한 Hydra 설정 | 종료 | 최신 값 갱신 | `tracking.log_config=true` |
| `config_diff.json` | 기준 실행과의 설정 차이 | 파일이 있을 때 | 최초 값 보존 | 확장 태그 사용 |
| `train_config.yaml` | LibreYOLO에 적용한 최근 설정 | 종료 | 최신 값 갱신 | 로컬 파일 존재 |
| `progress.json` | 종료 시점의 LibreYOLO 로컬 지표 | 정상 종료 | 정상 종료 | 로컬 파일 존재 |
| `run.json`, `log.txt` | 최종 실행 상태와 실행 로그 | 종료 | 누적 갱신 | 스키마 2, MLflow ID 발급 후 |
| `status.json`, `summary.json` | 학습기 상태와 요약 | 종료 | 갱신 | 로컬 파일 존재 |
| `train_config.initial.yaml` | 최초 적용 설정 | 종료 | 최초 값 보존 | 파일 존재, `tracking.log_config=true` |
| `figures/loss_curve.png`, `figures/val_ap_curve.png` | 학습 손실과 검증 AP | 정상 종료 | 정상 종료 | 해당 곡선이 생성된 경우 |
| `checkpoints/best.pt` | 실행 폴더의 `weights/best.pt` | 정상 종료 | 정상 종료 | 파일 존재, `tracking.log_checkpoints=true` |

재개 후 업로드한 `progress.json`에는 이전 시도의 지표도 포함된다.
`best.pt`는 이전 시도에서 저장한 가중치일 수 있다.
기본 Compose에서는 파일을 닫은 뒤 한 번만 게시한다.
`results.csv`와 `summary.json`도 파일이 남아 있으면 올린다.
[학습 스크립트](../../../../scripts/train/run_training.py) · [자체 로거](../../../../src/tracking/train.py)

## 6. 연동 제약

- MLflow를 켠 신규 학습은 폴더 확보 전에 `/health`를 확인한다.
- 재개는 기존 MLflow Run ID가 있으면 서버 확인 후 Run을 조회한다.
- 각 요청의 대기 시간은 5초다. 재시도는 하지 않는다.
  실패하면 코드 `1`로 종료한다.
  신규 폴더를 만들거나 기존 실행 기록을 바꾸지 않는다.
- 학습 중 로거가 실패하면 로컬 학습은 계속된다.
  원인은 `log.txt`에서 확인한다.
- 데이터 로더 worker 시작 방식은 `forkserver`로 고정한다. (`fork` 시 학습 멈춤 방지)
- 태그와 아티팩트는 `TaggedMLflowLogger`에서 관리한다.
- callback에서 `mlflow.set_tags()`를 직접 호출하지 않는다.

## 7. 평가 Run

Phase 2 평가의 기록 규칙이다(2026-12-11 추가).
평가 조건과 지표 정의는 [evaluation-protocol](../evaluation/evaluation-protocol.md)에 있다.
[실험명](#3-experiment-이름-규칙) · [실행명](#4-run-이름-규칙)

### 7.1 Experiment와 이름

| 항목 | 규칙 |
|---|---|
| 기록 주체 | `scripts/eval/evaluate.py` (`tracking.eval`) |
| 실험 | 평가 데이터셋에 따른 그룹. 기본값은 `eval_<데이터셋 약칭>` |
| 기본 결과 루트 | `outputs/workspace/detect/` |
| 실행 식별 | 실행 UUID와 작업별 시각 폴더를 쓴다 |
| 표시 이름 | 새 평가 실행 폴더의 이름. 형식은 [4절](#4-run-이름-규칙) 참고 |

평가 실행 1건은 모델 1개, 분할 1개, 평가 조건 1세트다.
기존 3분할의 출처별 test 지표는 같은 실행의 예측으로 계산한다.
목적과 가설은 설명(7.4절)에 쓴다. 변경 내용은 태그(7.3절)에도 남긴다.

### 7.2 필수 Tags (평가 Run 값)

5.2절의 11개 태그를 평가 Run에도 붙인다.

| tag | 평가 Run 값 |
|---|---|
| `git_commit`, `git_branch`, `git_dirty` | 평가 실행 시점의 코드 상태 |
| `dataset`, `dataset_source`, `dataset_hash`, `split_hash` | 평가 데이터셋. 규칙은 5.2절과 같다 |
| `model` | `configs/train/model/` 이름. 예: `yolo9_p2-s` |
| `purpose` | `evaluation` |
| `run_id` | 평가 `run.json`의 `id` |
| `run_dir` | 실제 실행 경로. 기본값은 `outputs/workspace/detect/<timestamp>/`이다. 예측을 재사용해도 새 평가 폴더를 만든다 |

### 7.3 확장 Tags

기존 필수 태그 11개에 분류와 출처 정보를 추가한다.
아래 표는 주요 태그다. [전체 태그 정의](experiment-classification-log-design.md#51-tagging-schema)

| tag | 값 | 평가 Run | 신규 학습 Run (`extended_tags=true`) |
|---|---|---|---|
| `experiment.type` | `training`, `evaluation` | `evaluation` | `training` |
| `experiment.objective` | 실행 목적 | 기본 `baseline_eval` | 기본 `baseline_train` |
| `change.target` | [변경 대상 9종](../../../../src/tracking/schema.py) | 기본 `none` | 기본 `finetuning` |
| `change.scope` | 변경 범위 | 기본 `single` | 기본 `single` |
| `change.secondary_targets` | 추가 변경 대상 | 기본 `none` | 기본 `none` |
| `current_best.run_id` | 기준 모델의 실행 ID | 기본 `none` | 기본 `none` |
| `change.method` | 영문 소문자 snake_case. 예: `pretrained`, `vanilla_finetune` | 설정 값 | 설정 값(기본 `vanilla_finetune`) |
| `model.role` | `initial_baseline`, `finetuned`, `current_best`, `candidate` | 레지스트리의 역할 | 설정 값(기본 `candidate`) |
| `dataset.version` | `<dataset>@<dataset_hash>`. 예: `detect-person-all-640@1a2b3c4d5e6f` | 계산 | 계산 |
| `baseline.run_id` | 비교 기준 실행의 MLflow ID | 기본 `none` | 기본 `none` |
| `experiment.status` | `valid`, `invalid`, `failed`, `interrupted` | 7.8절 | 시작 `valid`, 예외 종료 `failed`, 중단 `interrupted` |
| `train.run_id` | 학습 실행의 MLflow ID | 기준 가중치는 `none`. 학습 기록의 ID가 없으면 `unknown` | `none` |

- MLflow tag 값은 문자열이다. 값이 없으면 `null` 대신 `none`을 쓴다.
- 점이 든 tag를 검색할 때는 이름을 백틱으로 감싼다.
  예: ``tags.`experiment.type` = 'evaluation' AND tags.`experiment.status` = 'valid'``
- 신규 학습 Run의 확장 태그는 `configs/train/tracking/mlflow.yaml`의 `extended_tags: true`로 켠다.
  [tracking.train](../../../../src/tracking/train.py)이 확장 태그를 만든다.
  [tracking.session](../../../../src/tracking/session.py)은 실패와 중단 시 로거의 `mark_failed`를 호출한다.
- 학습 중 예외가 나면 `experiment.status`를 `failed`로 갱신한다. 중단은 `interrupted`로 기록한다.
- 이관한 학습 실행은 3절에 따라 조회한다. 비교에는 8절의 전용 태그를 사용한다.

[평가 설정](../../../../configs/eval/evaluate.yaml)의 기본값은 `change_target=none`과 `change_method=pretrained`다.
[평가 로거](../../../../src/tracking/eval.py#L395)는 이 두 값을 설정에서 읽는다.
모델 ID만 바꾸면 학습 가중치에도 `pretrained`가 남을 수 있다.
아래는 기존 혼합 학습의 변경 내용을 평가 태그로 남기는 예다.

| 평가 목적 | `tracking.change_target` | `tracking.change_method` |
|---|---|---|
| 외부 사전 학습 가중치 평가 | `none` | `pretrained` |
| 기본 파인튜닝 모델 평가 | `finetuning` | `vanilla_finetune` |
| P2 헤드 구조 비교용 평가 | `architecture` | `p2_head` |

`model.role`은 모델 레지스트리에서 읽는다.
[기존 예측 재사용](../evaluation/eval-inference-architecture.md#기존-예측-재사용) 때도 태그는 새 평가 목적에 맞춰 지정한다.

### 7.4 Description

`mlflow.note.content`에 Markdown으로 쓴다.

```markdown
## 목적
<무엇을 확인하려는 평가인가>

## 가설
<기대하는 결과. 없으면 "없음">

## 변경 사항
<비교 기준 대비 바뀐 것. 기준 평가는 "없음">

## 비교 기준
<baseline.run_id의 모델 ID와 평가 Run 이름>
```

- 내용은 평가 설정에서 받는다. 비어 있으면 평가를 시작하지 않는다.
- 나중에 덧붙일 때는 끝에 날짜와 함께 쓴다. 앞 내용은 지우지 않는다.

외부 모델 4개의 `model.weights` 태그는 `weights/Libre*.pt`를 가리킨다.
등록한 학습 모델 5개는 각 실행의 `weights/best-epoch-0050.pt`를 가리킨다.
Logged Model과 Model Version의 경로 및 전체 SHA-256을 대조한다.
[50에폭 종료본](../data/dvc-tracking.md#1-추적-대상)은 재개 기록에서 찾는다.
선택적으로 업로드하는 `checkpoints/best.pt`는 전체 학습의 최고점이다. 등록된 50에폭 구간 최고점과 다를 수 있다.
[추론용 모델 내보내기](../evaluation/eval-inference-architecture.md#추론용-모델-내보내기)는 버전 또는 별칭에 기록한 경로와 SHA-256을 확인한다.
모델과 버전은 읽기만 한다. 서빙은 보류했다.

### 7.5 Params

| param | 내용 |
|---|---|
| `model.id` | 레지스트리 모델 ID. 예: `yolo9_p2-s.04c4875f.best` |
| `model.weights`, `model.weights_sha256` | 가중치 경로와 SHA-256 앞 12자리 |
| `model.class_map` | 예: `{0: 1}` |
| `model.train_run_dir` | 학습 실행 폴더. 사전 학습은 `none` |
| `eval.split`, `eval.annotation_file` | 평가 분할과 COCO 파일 |
| `inference.imgsz`, `inference.conf`, `inference.iou`, `inference.max_det`, `inference.batch` | 추론 조건 |
| `eval.conf_fixed`, `eval.iou_match` | 고정 기준값 |
| `eval.conf_sweep`, `eval.iou_sweep` | 스윕 범위. 예: `0.10:0.90:0.05` |
| `eval.metadata_build` | 메타데이터 `build.json` 파일 SHA-256의 앞 12자리. 없으면 `none` |
| `env.device`, `env.libreyolo`, `env.torch` | 추론 실행 환경. 평가 `run.json`의 값이다. 값이 없으면 `unknown` |

### 7.6 Metrics

이름은 `eval/<분할>/<지표>`다. 스텝은 0이다.

| 지표 | 예 |
|---|---|
| COCO | `eval/val/AP50-95`, `eval/val/AP50`, `eval/val/AP75`, `eval/val/AP_small`, `eval/val/AP_medium`, `eval/val/AR100` |
| 고정 기준값 | `eval/val/fixed/precision`, `eval/val/fixed/recall`, `eval/val/fixed/f1`, `eval/val/fixed/tp`, `eval/val/fixed/fp`, `eval/val/fixed/fn` |
| `best_conf` | `eval/val/best/conf`, `eval/val/best/f1`, `eval/val/best/precision`, `eval/val/best/recall` |
| 배경 이미지 | `eval/val/neg/fp_images`, `eval/val/neg/fp` |
| 지연 | `eval/latency/mean_ms`, `eval/latency/p95_ms` |
| 출처별 test | `eval/test-101/AP50-95`, `eval/test-110/fixed/recall` 등 |

- 학습 Run의 `val/<지표>`와 이름이 겹치지 않는다. 앞에 `eval/`이 붙는다.

### 7.7 Artifacts

평가가 성공하고 `tracking.log_artifacts=true`일 때의 규칙이다.
[평가 기록 코드](../../../../src/tracking/eval.py)에 따라 존재하는 파일만 올린다.

| 파일 | MLflow에 저장 |
|---|---|
| `config.yaml`, `config_diff.json`, `run.json`, `metrics.json`, `latency.json` | 예 |
| `confusion_matrix.csv`, `curves/`, `slices.csv`, `qualitative/cases.csv` | 예 |
| `figures/`의 `confusion_matrix.png`, `pr_curve.png`, `f1_conf_curve.png`, `iou_sweep.png` | 예 |
| `per_image.csv`, `log.txt` | 예 |
| `predictions.json`, `matches.jsonl` | 기본으로 게시한다. `tracking.log_predictions=false`면 로컬에만 유지한다. 기존 평가는 동기화 명령에 `--include-raw --apply`를 지정한다 |

- 파일 형식: [eval-inference-architecture 5.3절](../evaluation/eval-inference-architecture.md#53-평가-실행-폴더)

### 7.8 실패·무효 Run

| 상태 | 조건 | MLflow Run 상태 | `experiment.status` |
|---|---|---|---|
| 성공 | 평가를 끝냈다 | `FINISHED` | `valid` |
| 실패 | 평가 중 예외가 났다 | `FAILED` | `failed` |
| 무효 | 사용자가 비교에서 빼기로 정했다 | 그대로 | `invalid` |

- 실패와 무효 Run은 지우지 않는다.
- 비교와 보고는 `experiment.status = 'valid'`인 Run만 쓴다.
- 사용자가 무효를 결정하면 `invalid`로 바꾼다.
  이유를 Description 끝에 날짜와 함께 쓴다.
- [자동 링크](#실행-로그와-연관-실행)는 Description 상단에서 갱신한다. 지표, 파라미터와 다른 태그는 유지한다.

### 7.9 학습 Run과 연결

| 방향 | 방법 |
|---|---|
| 평가 → 학습 | `train.run_id` tag, `model.train_run_dir` param |
| 평가 → 기준 평가 | `baseline.run_id` tag |
| 학습 → 평가 | ``tags.`train.run_id` = '<학습 MLflow Run ID>'``로 검색한다 |

- 학습 Run의 Description에 후속 평가 링크를 표시한다. 원본 학습 지표는 유지한다.

## 8. 비교 Run

[비교 설정](../../../../configs/eval/compare.yaml)의 기본 실험은 `compare_<데이터셋 약칭>`다.
[비교 기록 코드](../../../../src/tracking/eval.py)는 `kind=compare`와 `experiment.objective=compare`를 붙인다.
`tracking.kind=none`이면 로컬에만 기록한다.

| 항목 | 확인할 값 |
|---|---|
| 평가 출처 | `run_a.evaluation_run_id`와 `run_b.evaluation_run_id`는 각각 로컬 UUID다. MLflow ID는 `evaluation_mlflow_run_id`로 구분한다 |
| 모델 출처 | `run_a.model_id`, `run_b.model_id`와 각 `sha256` |
| 비교 지표 | B에서 A를 뺀 `delta/coco/*`, `delta/fixed/*`와 조건이 맞는 `delta/latency/*` |
| 아티팩트 | `log.txt`, `run.json`, `config.yaml`, `metrics.json`, `comparison.csv`, 생성된 `slices_delta.csv` |

MLflow ID가 있는 입력은 원래 평가의 상태와 로컬 UUID를 대조한다.
[전체 비교 규칙](../evaluation/evaluation-protocol.md#10-비교-규칙)을 참조한다.

관련 페이지: [training-architecture](../training/training-architecture.md), [libreyolo-mlflow](../../records/libreyolo/libreyolo-mlflow.md), [eval-inference-architecture](../evaluation/eval-inference-architecture.md)
