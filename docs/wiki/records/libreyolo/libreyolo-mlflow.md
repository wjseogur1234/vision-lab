---
type: record
version: "0.2.6"
tags: [libreyolo, mlflow, experiment-tracking]
phase: [1]
sources: ["wiki/records/libreyolo/libreyolo-model-reference.md", "wiki/specs/adr/adr-0006-mlflow-experiment-names.md", "wiki/specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md", "wiki/GLOSSARY.md"]
created: 2026-11-24
updated: 2026-12-21
---

# LibreYOLO MLflow 연동

LibreYOLO 1.8.0은 Python API로 `MLflowLogger`를 연결할 수 있다.
아래 예시는 도입 당시 로거의 동작을 조사한 기록이다.

> [!note] 갱신됨 (2026-12-20)
> MLflow 추적을 켠 실행은 [프로젝트 서버](../../specs/tracking/mlflow-tracking-spec.md#프로젝트-서버-설정)에 기록한다.
> [실험과 실행](../../GLOSSARY.md#학습과-실험-기록)을 찾을 때는 [현재 실험명](../../specs/tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)을 쓴다.
> 에폭별 지표는 [현재 기록 형식](../../specs/training/training-architecture.md#현재-학습-실행의-기록-형식)의 `progress.json`에서 확인한다.

> [!note] 근거 (2026-11-24)
> 설치된 `libreyolo==1.8.0` 코드와 [Experiment loggers 문서](https://www.libreyolo.com/docs/train/loggers)를 확인했다.
> 문서는 "Verified against LibreYOLO v1.6.0"이라고 적는다.

## 1. 지원 여부

- LibreYOLO는 `MLflowLogger`를 제공한다. 코드 위치는 `libreyolo/training/loggers/mlflow_logger.py`다.
- 다른 logger도 있다: `tensorboard`, `wandb`, `comet`, `clearml`, `neptune`, `dvclive`.
- `libreyolo[mlflow]` extra로 `mlflow`를 설치한다.
- 현재 `uv.lock`의 `mlflow` 버전은 3.18.0이다(2026-12-05 확인).

## 2. 사용 방법

CLI에는 logger 옵션이 없다. `libreyolo train --help`에는 `--log-interval`만 있다.
그래서 Python API로 학습한다.

아래는 모델 객체 `model`을 준비했다고 가정한 당시의 코드 예시다.
`sqlite:///mlflow.db`는 명령을 실행한 작업 폴더에 로컬 DB를 만든다.
프로젝트 서버에 기록할 때는 [학습 명령](../../../../README.md#학습)을 쓴다.

```python
from libreyolo.training import MLflowLogger

model.train(
    data="configs/data/aihub101-ped-mini.yaml",
    epochs=1,
    loggers=[MLflowLogger(
        tracking_uri="sqlite:///mlflow.db",
        experiment_name="aihub101-ped",
        run_name="yolox-s_mini",
        log_artifacts=True,
        log_checkpoints=False,
    )],
)
```

- `loggers="mlflow"`처럼 이름만 써도 된다.
- `tracking_uri`를 생략하면 `MLFLOW_TRACKING_URI` 환경 변수를 쓴다.
- MLflow 3.x에서 로컬 `./mlruns`를 쓰려면 `MLFLOW_ALLOW_FILE_STORE=true`가 필요하다.
- `log_checkpoints=True`면 `weights/best.pt`도 올린다.

## 3. 기록되는 항목

| 종류 | 내용 | 시점 |
|---|---|---|
| params | 학습 설정 전체 | 학습 시작 |
| metrics | `train/loss`, `train/loss/<구성 요소>`, `lr/<그룹>`, `val/<지표>`, `time/epoch_seconds` | epoch마다. step은 1부터 시작 |
| artifacts | `results.csv`, `train_config.yaml`, `summary.json` | 학습 끝 |
| run 이름 | 기본값 `<계열><크기>-<작업>`. 예: `yoloxs-detect` | 학습 시작 |

> [!note] 갱신됨 (2026-11-26 시험)
> 1.8.0은 `results.csv`, `summary.json`을 만들지 않는다. `metrics.jsonl`을 쓴다.
> 그래서 기본 logger는 `train_config.yaml`만 올린다.
> 당시 프로젝트는 기본 로거를 상속해 `metrics.jsonl`을 올렸다. ([training-architecture 10.1절](../../specs/training/training-architecture.md#101-mlflow-시험-결과-2026-11-26))

- 검증 결과 그림은 올리지 않는다.
- 학습 중에 logger가 실패하면 그 logger만 꺼진다. 학습은 계속된다.
- 실패한 학습은 run 상태를 `FAILED`로 닫는다.

## 4. 기록되지 않는 항목

다음 항목은 직접 추가해야 한다.

| 항목 | 예 | 필요한 이유 |
|---|---|---|
| 데이터 출처 | `metadata.yaml`, 분할 파일 해시, `fraction`, 배경 비율 | 분할과 배경 비율이 바뀔 수 있다 |
| 코드 출처 | git 커밋, 수정된 파일 여부 | 결과를 다시 만들 수 있어야 한다 |

추가 방법은 두 가지다.

- `callbacks`의 `on_train_start`에서 `mlflow.set_tags()`를 호출한다.
- `MLflowLogger`를 상속해 시작할 때 tag를 추가한다.

> [!warning] callback 방식은 쓰지 않는다
> 시험에서 callback의 `set_tags`가 run을 먼저 열었다. 그래서 logger의 MLflow 기록이 꺼졌다.
> 프로젝트는 상속 방식을 쓴다. ([training-architecture 10.1절](../../specs/training/training-architecture.md#101-mlflow-시험-결과-2026-11-26))

`callbacks`는 함수 또는 `on_train_start`, `on_train_epoch_end`, `on_train_end`, `on_train_exception`을 가진 객체를 받는다.
앞의 세 hook에서 난 예외는 학습을 끝낸다.

## 5. 도입할 때 할 일 (완료)

> [!note] 갱신됨 (2026-12-05)
> 아래 네 항목은 모두 반영했다. 구현은 [training-architecture](../../specs/training/training-architecture.md)에 있다.

1. `pyproject.toml`의 `train` 그룹에 `libreyolo[mlflow]`를 추가한다. 이미지를 다시 빌드한다.
2. CLI 대신 쓸 학습 스크립트를 만든다. 이 스크립트가 데이터·코드 출처 tag를 붙인다.
3. tracking 저장소와 artifact 위치를 정한다.
4. UI를 쓰려면 `compose.yaml`에 포트를 연다.

## 6. 결정 이력

> [!note] 갱신됨 (2026-12-12)
> 당시 학습은 `person-detection/train`에 기록했다.
> 평가는 `person-detection/eval`에 기록했다.
> 실행 폴더 이름을 MLflow 표시 이름으로 쓴다.
> 스모크 학습은 로컬에만 기록한다. [ADR-0011](../../specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md)

- [x] tracking 저장소: compose `mlflow` 서비스 + SQLite. ([training-architecture 10.2절](../../specs/training/training-architecture.md#102-mlflow-서버-구성))
- [x] artifact 위치: `outputs/mlflow/artifacts/`.
- [x] experiment 이름: `<과제>/<데이터셋>/<단계>`. `person`으로 바꿈 (2026-12-06, [ADR-0004](../../specs/adr/adr-0004-short-run-dataset-names.md)). `person-detection`으로 바꿈 (2026-12-07, [ADR-0006](../../specs/adr/adr-0006-mlflow-experiment-names.md)). ([training-architecture 10.3절](../../specs/training/training-architecture.md#103-experiment-이름과-tag))
- [x] tag 목록: training-architecture 10.3절.
- [x] run 이름 규칙: `<모델>_<데이터셋>`, 겹치면 `-vN` (2026-11-29). `run-<번호 3자리>`로 바꿈 (2026-12-06, ADR-0004).
- [x] `smoke-mini` 결과를 MLflow에 다시 올릴지: 올리지 않는다(2026-12-05).
  - `smoke-mini`는 MLflow 연동 전에 CLI로 학습했다. 결과 폴더는 지금 없다.
  - 같은 조건의 재학습 `yolox-s_aihub101-ped-mini`가 MLflow에 기록돼 있다.
  - 확인한 파일: `outputs/mlflow/artifacts/`의 `best.pt`, `metrics.jsonl`, `train_config.yaml`.

확정한 기록 규격은 [mlflow-tracking-spec](../../specs/tracking/mlflow-tracking-spec.md)에 정리했다. 이 페이지가 그 근거다.

> [!question] `libreyolo monitor`
> run 파일을 읽어 보여 주는 읽기 전용 대시보드다. MLflow를 대신하지 못한다. 쓰임은 확인하지 않았다.

관련 페이지: [mlflow-tracking-spec](../../specs/tracking/mlflow-tracking-spec.md), [libreyolo-models](libreyolo-models.md), [분할 계획 8.2절](../../plans/phase_0/data/dataset-split-plan.md#82-학습-확인)
