---
type: requirements
version: "0.1.1"
tags: [mlflow, experiment-tracking, training, spec]
sources: ["wiki/phase_1/analyses/libreyolo-mlflow.md", "wiki/phase_1/analyses/training-architecture.md"]
created: 2026-11-29
updated: 2026-12-05
---

# MLflow 실험 기록 규격

모든 모델 학습의 MLflow 기록 기준을 정의한다.
근거는 [libreyolo-mlflow](../phase_1/analyses/libreyolo-mlflow.md)와 [training-architecture](../phase_1/analyses/training-architecture.md)에 있다.

## 1. 적용 범위

- `scripts/train.py`로 실행하는 모든 학습에 적용한다.
- 예외: MLflow 서버가 꺼져 있을 때는 `tracking=none`으로 실행한다.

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

## 3. Experiment 이름 규칙

- 형식은 `<과제>/<데이터셋>/<단계>`다.
- 예: `ped/aihub101/phase1`.
- 데이터셋 버전(`v1`, `v2`)은 experiment 이름에 넣지 않는다. `dataset` tag로 구분한다.

## 4. Run 이름 규칙

- 기본 형식은 `<모델>_<데이터셋>`이다. 예: `yolox-s_aihub101-ped-v2`.
- 같은 이름이 이미 있으면 `-v2`, `-v3` 순서로 버전을 올린다. 기존 결과를 덮어쓰지 않는다.
- 중단된 학습을 이어할 때(`resume=true`)만 같은 run 이름을 다시 쓴다.

## 5. 필수 기록 항목

### 5.1 Params와 Metrics

- Params: LibreYOLO `train()` 설정 전체를 학습 시작 시 기록한다.
- Metrics: epoch마다 `train/loss`, `train/loss/<항목>`, `lr/<그룹>`, `val/<지표>`, `time/epoch_seconds`를 기록한다.

### 5.2 필수 Tags

| tag | 값 예 | 출처 |
|---|---|---|
| `git_commit` | `e85b1f7` | `training.provenance` |
| `git_branch` | `refactor/hydra-config` | `training.provenance` |
| `git_dirty` | `true`, `false` | `training.provenance` |
| `dataset` | `aihub101-ped-v2` | `training.provenance` (`metadata.yaml`) |
| `split_hash` | 분할 파일 해시 | `training.provenance` |
| `model` | `yolox-s` | `scripts/train.py` (`model.id`) |
| `purpose` | `manual`(기본), `smoke`, `baseline` | `scripts/train.py` (`purpose` 값. `experiment` 그룹이 바꾼다) |

- git에 수정된 파일이 있어도 학습을 막지 않는다. `git_dirty=true`로 기록한다.

### 5.3 Artifacts

파일 이름과 업로드 시점은 학습 코드와 로거가 정한다.
예를 들어 `mlflow.log_dict(cfg, "config.yaml")`은
현재 run에 `config.yaml`을 저장한다. [MLflow log_dict](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.html#mlflow.log_dict)

- MLflow run을 열면 Hydra 실행 설정을 `config.yaml`로 올린다.
  `tracking.log_config`와 `tracking.log_artifacts`가 모두 `true`일 때 적용한다.
  두 설정의 기본값은 `true`다.
  자체 로거가 설정의 참조값을 풀어 받은 뒤
  `mlflow.log_dict`로 현재 run에 기록한다.
  이 경로는 Hydra의 로컬 설정 파일 생성과 독립적이다.
  [학습 스크립트](../../../scripts/train.py) · [자체 로거](../../../src/training/tracking.py) · [MLflow log_dict](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.html#mlflow.log_dict)
- 학습 종료 시 아래 파일을 올린다.
  - `train_config.yaml`
  - `metrics.jsonl`
  - `weights/best.pt` (`log_checkpoints=true`일 때)

## 6. 연동 제약

- 데이터 로더 worker 시작 방식은 `forkserver`로 고정한다. (`fork` 시 학습 멈춤 방지)
- tag 기록과 `metrics.jsonl`·`best.pt` 업로드는 `MLflowLogger`를 상속한 `TaggedMLflowLogger`에서 처리한다.
- callback에서 `mlflow.set_tags()`를 직접 호출하지 않는다.

관련 페이지: [training-architecture](../phase_1/analyses/training-architecture.md), [libreyolo-mlflow](../phase_1/analyses/libreyolo-mlflow.md)
