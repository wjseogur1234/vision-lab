---
type: requirements
version: "0.4.0-draft.7"
tags: [mlflow, experiment-tracking, training, spec]
sources: ["wiki/phase_1/analyses/libreyolo-mlflow.md", "wiki/phase_1/analyses/training-logging-design.md", "adr/adr-0004-short-run-dataset-names.md", "adr/adr-0006-mlflow-experiment-names.md"]
created: 2026-11-29
updated: 2026-12-08
---

# MLflow 실험 기록 규격

모든 모델 학습의 MLflow 기록 기준을 정의한다.
학습 상태는 로컬의 `run.json`을 기준으로 본다.
호환성 변경 사항은 학습 실행 기록 설계에 정리했다.
[학습 실행 기록 설계](../phase_1/analyses/training-logging-design.md#호환성-기준)

## 1. 적용 범위

- `scripts/training/train.py`로 실행하는 모든 학습에 적용한다.
- 기본 학습과 `experiment=baseline`은 `tracking=mlflow`를 사용한다.
  `experiment=baseline`은 `person`을 기본 100에폭 학습한다.
  결과는 `outputs/runs/detect/<실행명>/`에 저장한다.
- `experiment=smoke`는 기본으로 `tracking=none`을 사용한다.
  `person-mini`를 1에폭 학습한다. MLflow 서버는 필요 없다.
  로그와 체크포인트는 `outputs/smoke/<실행명>/`에 저장한다.
  MLflow 연동을 점검하려면 `experiment=smoke tracking=mlflow`로 실행한다.
  이때도 로컬 결과는 `outputs/smoke/<실행명>/`에 저장한다.
- 신규 학습에서 `tracking=none`을 지정하면 로컬에만 기록한다.
  `run.json`의 `mlflow_run_id`는 `null`이다.
  [조회 예시](../phase_1/analyses/training-naming-plan.md#실제-실행-기록-확인)
- 재개는 기존 실행의 MLflow Run ID를 따른다.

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

- `compose.yaml`의 `mlflow` 서비스 1개가 SQLite DB에 쓴다.
- 학습 컨테이너는 `http://mlflow:5000`으로 기록을 보낸다.
- DB 파일은 `outputs/mlflow/mlflow.db`에 둔다.
- artifact는 `outputs/mlflow/artifacts/`에 둔다.
- 호스트 포트는 `127.0.0.1:5000`에만 연다. 원격 접속은 SSH 포트 포워딩을 쓴다.
- 서버 이미지의 `mlflow` 버전은 학습 컨테이너와 맞춘다.

> [!note] 0.3.0 발행
> 2026-12-06에 2차 검증을 근거로 발행했다. [학습 기록 설계 0.2.0 검증 결과](../phase_1/analyses/training-logging-design.md#2차-검증-결과)
> 3절, 4절, 5.2절의 이름과 태그 규칙을 바꿨다. [ADR-0004](../../adr/adr-0004-short-run-dataset-names.md)
> 최초 실행의 experiment와 표시 이름은 재개 시에도 유지한다.
> 이전 규칙: experiment `ped/aihub101/phase1`, 실행 폴더 `<모델>_<데이터셋>`, 반복 시 `-vN`.

## 3. Experiment 이름 규칙

Experiment 이름은 해결할 문제를 영문 소문자 단어로 쓰고 하이픈으로 잇는다.
보행자 탐지의 기본값은 `person-detection`이다.
모델이나 데이터 출처가 달라도 같은 문제의 Run은 한 Experiment에 모은다.
성능을 비교할 때는 평가 데이터와 분할도 확인한다. [ADR-0006](../../adr/adr-0006-mlflow-experiment-names.md) · [MLflow Experiments](https://mlflow.org/docs/latest/ml/tracking/#experiments)

| MLflow UI에서 찾을 것 | 이름 또는 검색 예 |
|---|---|
| 보행자 탐지 실험 | Experiment `person-detection` |
| 개별 실행 | Run `run-001`. 로컬 실행 폴더와 같은 이름 |
| 기준선 실행 | `tags.purpose = 'baseline'` |
| 추적한 스모크 실행 | `tags.purpose = 'smoke'` |
| 표시 이름이 같은 Run 중 하나 | `tags.run_dir = 'outputs/smoke/run-001'` |
| 모델과 데이터셋 조합 | `tags.model = 'yolox-s' AND tags.dataset = 'person'` |
| 같은 이름으로 만든 데이터의 버전 | `dataset_hash`와 `split_hash` 태그 |

Hydra의 `experiment=baseline`은 학습 설정을 선택한다.
MLflow Experiment 이름은 `tracking.experiment`에서 읽는다.
기본 스모크는 로컬에만 기록한다. 명시적으로 MLflow를 켠 스모크는 같은 Experiment에 `purpose=smoke`로 기록한다.
추적한 스모크와 기준선은 표시 이름이 같아도 별개의 Run이다.
MLflow는 현재 실행에서 로거가 보낸 지표와 파일을 받는다.
로컬 폴더에만 있는 이전 실행은 자동 등록되지 않는다.
이전 `person`과 `ped/aihub101/phase1`의 실행은 기존 Experiment에서 조회한다.
재개 시에는 저장된 MLflow Run ID로 해당 실행을 다시 연다.

## 4. Run 이름 규칙

가공 데이터셋은 요청한 이름을 쓴다. 학습 실행에는 별도로 번호를 부여한다.
데이터셋과 실행의 연결은 5.2절의 태그에서 확인한다. [ADR-0005](../../adr/adr-0005-processed-dataset-names.md)

| 대상 | 형식 | 예 |
|---|---|---|
| 데이터셋 | 기본 이름 | `person`, 반복 시 `person-v2` |
| 축소본 | 축소본 이름 | `person-mini`, 반복 시 `person-mini-v2` |
| 기본 실행 폴더 | `outputs/runs/<task>/run-<번호 3자리>/` | `outputs/runs/detect/run-001/` |
| 스모크 실행 폴더 | `outputs/smoke/run-<번호 3자리>/` | `outputs/smoke/run-001/` |

- 전처리 시 같은 이름의 폴더나 학습용 YAML이 있으면 `-v2`부터 빈 번호를 찾는다.
- 실행 번호는 결과 루트의 `run-<번호>` 중 가장 큰 값에 1을 더한다.
- 결과 루트마다 번호를 따로 매긴다. 스모크와 기준선은 각각 `run-001`부터 시작한다.
- 999를 넘으면 자릿수를 늘린다. 예: `run-1000`.
- `name`을 직접 지정할 수 있다. 이름이 겹치면 `_2`, `_3`을 붙인다.
- `project`를 직접 지정하면 그 값을 결과 루트로 쓴다.
- MLflow Run의 표시 이름은 확보한 폴더 이름과 같다.
- 두 경로의 실행이 모두 `run-001`이면 MLflow Run 표시 이름도 같다.
  `purpose` 태그, `run_dir` 태그, MLflow Run ID로 구분한다.
- 프로젝트 Run ID와 MLflow Run ID는 `run.json`에서 확인한다.

### 재개

```bash
docker compose run --rm lab python scripts/training/train.py \
  resume=outputs/runs/detect/run-001
```

재개할 때는 실행 폴더만 지정한다.
저장된 설정과 해당 폴더의 `weights/last.pt`를 쓴다.
`run.json`의 `mlflow_run_id`로 같은 MLflow Run을 연다.
ID가 `null`이면 로컬에만 기록한다.
기존 실행 기록이 없거나 이동한 폴더는 재개를 거부한다.
[재개 설정 이력](../phase_1/analyses/training-logging-design.md#재개-설정-이력)

## 5. 필수 기록 항목

### 5.1 Params와 Metrics

- 파라미터는 신규 학습 시작 시 LibreYOLO의 유효 설정에서 기록한다.
- 학습 지표는 에폭마다 기록한다. 예를 들면 `train/loss`, `lr/<그룹>`, `val/<지표>`, `time/epoch_seconds`가 있다.
  지표의 뜻은 [libreyolo-metrics](../phase_1/concepts/libreyolo-metrics.md)를 본다.
  스텝은 에폭 번호다.
- 재개 시 파라미터와 태그는 최초 값을 유지한다.
- 재개 시 같은 MLflow Run에 지표를 추가한다.
  지표가 체크포인트보다 더 진행됐다면 같은 에폭이 다시 기록될 수 있다.
  `run.json`의 `resumes[].start_epoch`에서 재개 경계를 확인한다.

`tracking=mlflow`이면 시스템 지표도 기본으로 수집한다.
기본값은 `tracking.log_system_metrics=true`다.
시스템 지표는 에폭별 학습 지표와 다르다.

| 구분 | 에폭별 학습 지표 | 시스템 지표 |
|---|---|---|
| 기록 주체 | LibreYOLO 로거 | MLflow 시스템 지표 모니터 |
| 기록 시점 | 에폭이 끝날 때 | 실행 중 10초마다 (MLflow 기본값) |
| 스텝 | 에폭 번호 | 수집 순번. 에폭 번호와 다르다 |
| 이름 예 | `train/loss`, `val/mAP50` | `system/cpu_utilization_percentage`, `system/gpu_0_utilization_percentage` |
| MLflow 화면 | Model metrics | System metrics |
| 로컬 파일 | `metrics.jsonl` | 없음 |
| MLflow 기록 끄기 | `tracking=none` | `tracking.log_system_metrics=false` |

- CPU·GPU 사용률과 메모리 사용량은 **System metrics**에서 확인한다.
- 값은 `lab` 컨테이너에서 보이는 장비의 사용량이다.
- `tracking.log_system_metrics=false`는 시스템 지표만 끈다. 학습 지표는 그대로 기록한다.
- 모델 성능은 학습 지표로 비교한다. 시스템 지표는 자원 사용량 확인에 쓴다.
- 재개는 최초 `config.yaml`의 값을 따른다.
  이 키가 없는 이전 실행은 MLflow 기본값을 따른다. 기본값에서는 수집하지 않는다.

근거는 `lab` 이미지의 MLflow 3.18.0 소스다(2026-12-07 확인).
[MLflow System Metrics](https://mlflow.org/docs/latest/ml/tracking/system-metrics/) · [시스템 지표 모니터 소스](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/system_metrics/system_metrics_monitor.py) · [자체 로거](../../../src/training/tracking.py)

### 5.2 필수 Tags

| tag | 값 예 | 출처 |
|---|---|---|
| `git_commit` | 학습 시점의 전체 Git SHA | `training.provenance` |
| `git_branch` | `refactor/hydra-config` | `training.provenance` |
| `git_dirty` | `true`, `false`, `unknown` | `training.provenance` |
| `dataset` | `person` | `training.provenance` (`metadata.yaml`의 `name`) |
| `dataset_source` | `101.교통문제_해결을_위한_CCTV_교통_데이터(시내도로)` | `training.provenance` (`metadata.yaml`의 `dataset_folder`) |
| `dataset_hash` | `a46ccda46855` (person), `unknown` (mini) | 가공 데이터 DVC 포인터의 `outs[0].md5` 앞 12자리 |
| `split_hash` | 분할 파일 SHA-256의 앞 12자리 | `training.provenance` |
| `model` | `yolox-s` | `scripts/training/train.py` (`model.id`) |
| `purpose` | `manual`(기본), `smoke`, `baseline` | `scripts/training/train.py` (`purpose` 값. `experiment` 그룹이 바꾼다) |
| `run_id` | 프로젝트 Run UUID | `run.json` |
| `run_dir` | `outputs/runs/detect/run-001` | `run.json` (저장소 루트 기준 상대 경로) |

- Git에 수정된 파일이 있어도 학습을 계속한다. `git_dirty=true`로 기록한다.
- Git 정보나 분할 해시를 읽을 수 없으면 해당 값은 `unknown`이다.
- `dataset_source`는 원본 폴더 이름을 그대로 쓴다. 원본이 여러 개면 `,`로 잇는다.
- DVC 포인터가 없으면 `dataset_hash`는 `unknown`이다.

### 5.3 Artifacts

파일은 MLflow Run의 아티팩트 최상위에 올린다.
`tracking.log_artifacts=true`일 때 아래 규칙을 적용한다.
`log_artifacts`, `log_config`, `log_checkpoints`의 기본값은 `true`다.

| MLflow 파일 | 내용 | 신규 학습 | 재개 | 추가 조건 |
|---|---|---|---|---|
| `config.yaml` | 참조를 해석한 Hydra 설정 | Run 시작 | 최초 값 보존 | `tracking.log_config=true` |
| `train_config.yaml` | LibreYOLO에 적용한 최초 설정 | Run 시작과 정상 종료 | 최초 값 보존 | 로컬 파일 존재 |
| `metrics.jsonl` | 종료 시점의 LibreYOLO 로컬 지표 | 정상 종료 | 정상 종료 | 로컬 파일 존재 |
| `best.pt` | 실행 폴더의 `weights/best.pt` | 정상 종료 | 정상 종료 | 파일 존재, `tracking.log_checkpoints=true` |

재개 후 업로드한 `metrics.jsonl`에는 이전 시도의 지표도 포함된다.
`best.pt`는 이전 시도에서 저장한 가중치일 수 있다.
LibreYOLO 기본 로거는 신규 학습 종료 시
`results.csv`와 `summary.json`도 파일이 있으면 올린다.
[학습 스크립트](../../../scripts/training/train.py) · [자체 로거](../../../src/training/tracking.py)

## 6. 연동 제약

- MLflow를 켠 신규 학습은 폴더 확보 전에 `/health`를 확인한다.
- 재개는 기존 MLflow Run ID가 있으면 서버 확인 후 Run을 조회한다.
- 각 요청의 대기 시간은 5초다. 재시도는 하지 않는다.
  실패하면 코드 `1`로 종료한다.
  신규 폴더를 만들거나 기존 실행 기록을 바꾸지 않는다.
- 학습 중 로거가 실패하면 로컬 학습은 계속된다.
  원인은 `execution.log`에서 확인한다.
- 데이터 로더 worker 시작 방식은 `forkserver`로 고정한다. (`fork` 시 학습 멈춤 방지)
- 태그와 아티팩트는 `TaggedMLflowLogger`에서 관리한다.
- callback에서 `mlflow.set_tags()`를 직접 호출하지 않는다.

관련 페이지: [training-architecture](../phase_1/analyses/training-architecture.md), [libreyolo-mlflow](../phase_1/analyses/libreyolo-mlflow.md)
