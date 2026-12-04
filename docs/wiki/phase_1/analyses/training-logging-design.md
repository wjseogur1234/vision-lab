---
type: analysis
version: "0.1.0-draft.3"
tags: [training, logging, hydra, mlflow]
sources: ["wiki/phase_1/analyses/training-architecture.md", "wiki/requirements/mlflow-tracking-spec.md"]
created: 2026-12-04
updated: 2026-12-04
---

# 전처리·학습 실행 기록 설계 (초안)

각 학습 실행의 로그와 설정을 한 폴더에서 확인한다.
데이터 검사에서 실패해도 오류와 설정을 찾을 수 있어야 한다.
실행 간 지표와 설정은 MLflow에서 비교한다.
전처리 기록 경로는 별도 설계 항목으로 둔다.
[현재 학습 기록 형식](training-architecture.md#현재-학습-실행의-기록-형식)

## 학습 결과 폴더 이름

Ultralytics YOLO의 `runs/<task>/<실행명>/` 규칙을 적용한다.
프로젝트의 기본 경로는 `outputs/runs/<task>/`다.
현재 지원하는 `task`는 객체 탐지(`detect`)다.
기본 실행명은 `train`이다.
[Ultralytics YOLO 학습 결과 경로](https://docs.ultralytics.com/modes/train/#where-training-results-are-saved)

```text
outputs/runs/detect/
├── train/              # 첫 학습
│   ├── train.log           # 데이터 검사부터 학습 종료까지
│   ├── config.yaml         # Hydra가 조합한 최종 실행 설정
│   ├── train_config.yaml   # LibreYOLO 학습 설정
│   ├── metrics.jsonl       # 에폭별 지표
│   ├── status.json         # 학습 상태
│   └── weights/
│       ├── best.pt
│       └── last.pt
├── train-2/            # train이 있을 때
└── train-3/            # train과 train-2가 있을 때
```

- `name=baseline`이면 `detect/baseline/`에 쓴다.
- 같은 이름의 경로가 있으면 `-2`부터 빈 번호를 찾는다.
  예를 들어 `baseline/`이 있으면 `baseline-2/`에 쓴다.
- 증분은 `project`가 가리키는 폴더 안에서 적용한다.
  `project`를 직접 지정하면 지정한 값을 결과 루트로 쓴다.
- `resume=true name=train-2`는 해당 실행을 이어서 학습한다.
  이전 경로의 실행은 `project=outputs/runs`와 기존 `name`을 지정한다.

## 로컬 로그와 설정

Hydra로 실행 설정을 조합한다.
Hydra의 날짜별 폴더와 파일 로그는 비활성화한다.
설정 조합 후 데이터 검사 전에 새 실행 폴더를 만든다.
최종 설정을 `config.yaml`에 쓴다.
데이터 검사와 학습 진행 메시지를 `train.log`에 쓴다.
각 메시지는 파일에 한 번만 기록한다.
재개 시 기존 `train.log` 끝에 이어 쓴다.
[현재 Hydra 설정](../../../../configs/common.yaml)

LibreYOLO에는 이미 정한 실행 폴더를 전달한다.
학습기가 같은 실행에 새 번호를 붙이면 안 된다.
기존 실행에 새 결과를 덮어쓰지 않도록 폴더를 확보한다.
데이터 검사에서 실패하면 오류와 설정을 같은 폴더에서 확인한다.
Hydra 설정 조합 실패는 콘솔에서 확인한다.

## MLflow 연결

최종 실행명을 MLflow run 이름으로 쓴다.
실행 폴더의 프로젝트 상대 경로를 태그로 기록한다.
로컬 `config.yaml`과 같은 설정을 아티팩트로 기록한다.
설정 업로드 조건은 기존 MLflow 기록 규격을 따른다.
모델과 데이터셋은 MLflow 태그에서도 확인한다.
학습 중에는 에폭별 지표를 기록한다.
데이터 검사 실패는 로컬 `train.log`에서 확인한다.
`tracking=none`이면 로컬 폴더에서 지표와 설정을 확인한다.
[MLflow 기록 규격](../../requirements/mlflow-tracking-spec.md)

### MLflow 저장소 전환

현재 서버의 아티팩트 경로는 `outputs/mlflow/artifacts/`다.
신규 서버에서 기본 `mlartifacts/`를 쓸지는 별도로 검토한다.
전환 시 기존 실행의 설정과 가중치를 열어 검증한다.
[MLflow 서버 문서](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/)

## 검증 기준

| 실행 조건 | 확인할 결과 |
|---|---|
| 학습 데이터 검사 실패 | `train.log`에서 오류를 찾는다. 같은 폴더에서 `config.yaml`을 연다. |
| 짧은 학습 성공 | 검사와 학습 메시지를 한 `train.log`에서 찾는다. 각 메시지가 한 번씩 기록된다. |
| MLflow를 켠 학습 | MLflow 이름과 폴더 이름이 같다. 폴더 경로 태그가 실제 경로와 일치한다. 두 곳의 `config.yaml` 값이 같다. |
| 새 학습 3회 | `detect/train/`, `detect/train-2/`, `detect/train-3/`에 각각 저장한다. |
| `name=baseline`으로 학습 2회 | `detect/baseline/`과 `detect/baseline-2/`에 저장한다. MLflow 표시 이름도 폴더 이름과 일치한다. |
| `resume=true name=train-2` | `detect/train-2/train.log` 끝에 재개 기록이 추가된다. |
| `tracking=none` | MLflow 서버 없이 학습한다. 로컬 설정과 학습 지표를 확인한다. |
| 같은 이름으로 학습 2개 동시 시작 | 실행마다 다른 폴더에 저장한다. |
