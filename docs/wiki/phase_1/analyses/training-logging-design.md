---
type: analysis
version: "0.1.0-draft.2"
tags: [training, logging, hydra, mlflow]
sources: ["wiki/phase_1/analyses/training-architecture.md", "wiki/requirements/mlflow-tracking-spec.md"]
created: 2026-12-04
updated: 2026-12-04
---

# 전처리·학습 실행 기록 설계 (초안)

목표는 두 가지다. 실패한 실행의 설정을 찾을 수 있어야 한다.
성공한 실행에서는 지표와 가중치를 함께 찾을 수 있어야 한다.
현재 배치는 [학습 실행의 기록 형식](training-architecture.md#현재-학습-실행의-기록-형식)을 참고한다.

기존 도구가 같은 경로에서 같은 의미의 값을 읽을 수 있으면 호환성을 유지한다.

## 제안 경로

| 기록 주체 | 제안 경로 | 생성 시점과 용도 |
|---|---|---|
| Hydra | `outputs/YYYY-MM-DD/HH-MM-SS/.hydra/` | 작업 함수 호출 전에 설정과 명령줄 변경값을 저장한다. |
| Hydra | 같은 폴더의 `<작업명>.log` | 전처리 또는 학습 스크립트의 로그 메시지를 남긴다. |
| LibreYOLO | `outputs/runs/<task>/<실행명>/` | 학습 중 지표와 상태를 쓴다. 체크포인트는 `weights/`에 쓴다. |
| MLflow | 서버 작업 폴더의 `mlflow.db`, `mlartifacts/` | 실험 지표와 업로드 파일을 보관한다. 서버 작업 폴더는 호스트에 영구 보관한다. |

**Hydra.** 단일 실행 경로와 설정 저장을 기본값으로 복원한다.
작업 로그도 기본 파일 핸들러를 사용한다.
기존 콘솔 로거가 파일 핸들러를 제거하거나 메시지를 두 번 출력하는지 확인한다.
전처리에도 같은 규칙을 적용한다.
데이터 검사에서 실패해도 당시 설정을 찾을 수 있다.
Hydra 설정 조합 자체가 실패한 경우는 이 보장의 범위 밖이다.
[Hydra 출력 디렉터리](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/working_directory/)

**학습 결과와 실험 연결.** Hydra 경로는 실행 시각으로 정한다.
LibreYOLO 경로는 `task`와 실행명으로 정한다.
두 폴더에 모두 `train.log`가 생길 수 있다.
앞쪽 파일에는 작업 로그를, 뒤쪽 파일에는 학습기 로그를 쓴다.
학습 시작 메시지에 LibreYOLO 결과 경로를 남긴다.
MLflow run에는 두 폴더의 프로젝트 상대 경로를 태그로 기록하는 방안을 제안한다.
`tracking=none`에서도 두 로컬 폴더로 실행을 추적할 수 있다.

**MLflow 전환.** 기존 서버는 `outputs/mlflow/artifacts/`를 사용한다.
새 저장소의 기본 폴더 이름은 `mlartifacts/`다.
기존 실험을 조회할 수 있도록 전환 방법을 먼저 정한다.
기존 run에서 설정 파일과 가중치를 열어 검증한다.
[MLflow 서버 문서](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/) · [프로젝트 저장 규격](../../requirements/mlflow-tracking-spec.md)

## 학습 결과 폴더 이름

Ultralytics YOLO의 `runs/<task>/<실행명>/` 규칙을 적용한다.
프로젝트의 기본 경로는 `outputs/runs/<task>/`다.
현재 지원하는 `task`는 객체 탐지(`detect`)다.
기본 실행명은 `train`이다.
[Ultralytics YOLO 학습 결과 경로](https://docs.ultralytics.com/modes/train/#where-training-results-are-saved)

```text
outputs/runs/detect/
├── train/              # 첫 학습
│   ├── train.log
│   ├── metrics.jsonl
│   └── weights/
├── train-2/            # train이 있을 때
└── train-3/            # train과 train-2가 있을 때
```

- `name=baseline`이면 `detect/baseline/`에 쓴다.
- 같은 이름의 경로가 있으면 `-2`부터 빈 번호를 찾는다.
  예를 들어 `baseline/`이 있으면 `baseline-2/`에 쓴다.
- 증분은 `project`가 가리키는 폴더 안에서 적용한다.
  `project`를 직접 지정하면 지정한 값을 결과 루트로 쓴다.
- MLflow run 이름에 최종 실행명을 쓴다.
  모델과 데이터셋은 MLflow 태그와 설정 파일에서 확인한다.
- `resume=true name=train-2`는 해당 실행을 이어서 학습한다.
  이전 경로의 실행은 `project=outputs/runs`와 기존 `name`을 지정한다.
- 이 명명 규칙은 Hydra 자동 출력 설정과 독립적이다.

## 검증 기준

| 실행 조건 | 확인할 결과 |
|---|---|
| 전처리 단일 실행 | 날짜별 폴더에 작업 로그와 `.hydra/` 설정 3개가 있다. |
| 학습 데이터 검사 실패 | 작업 로그에서 오류를 찾는다. 같은 폴더에서 실행 설정을 연다. |
| 짧은 학습 성공 | 로컬 지표에서 마지막 에폭을 찾는다. MLflow에서 같은 실행의 지표와 설정을 확인한다. |
| 새 학습 3회 | `detect/train/`, `detect/train-2/`, `detect/train-3/`에 각각 저장한다. |
| `name=baseline`으로 학습 2회 | `detect/baseline/`과 `detect/baseline-2/`에 저장한다. MLflow 표시 이름도 폴더 이름과 일치한다. |
| `resume=true name=train-2` | `detect/train-2/`를 사용한다. 새 실행 번호를 붙이지 않는다. |
| `tracking=none` | MLflow 서버 없이 학습한다. 로컬 설정과 학습 지표를 확인한다. |
| 같은 초에 단일 실행 2개 시작 | 기본 시각 경로가 겹치는지 확인한다. 동시 실행이 필요하면 이름 규칙을 별도로 정한다. |
