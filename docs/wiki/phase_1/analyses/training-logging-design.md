---
type: analysis
version: "0.1.0-draft.4"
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
│   ├── overrides.yaml      # 이 실행에 적용한 CLI 변경 내역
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
최종 설정과 CLI 변경 내역을 같은 실행 폴더에 쓴다.
데이터 검사와 학습 진행 메시지를 `train.log`에 쓴다.
각 메시지는 파일에 한 번만 기록한다.
재개 시 기존 `train.log` 끝에 이어 쓴다.
[현재 Hydra 설정](../../../../configs/common.yaml)

LibreYOLO에는 이미 정한 실행 폴더를 전달한다.
학습기가 같은 실행에 새 번호를 붙이면 안 된다.
기존 실행에 새 결과를 덮어쓰지 않도록 폴더를 확보한다.
데이터 검사에서 실패하면 오류와 설정을 같은 폴더에서 확인한다.
Hydra 설정 조합 실패는 콘솔에서 확인한다.

## Hydra 기능 적용 범위

| 기능 | 초안의 동작 |
|---|---|
| 설정 조합 | `defaults`로 모델·추적 도구·실험 설정을 조합한다. `${...}` 변수 참조를 유지한다. [학습 설정](../../../../configs/train/train.yaml) |
| CLI 오버라이드 | 값 수정, `+` 추가, `~` 삭제를 지원한다. 탭 자동 완성은 명령을 입력하는 셸에 설정한다. [오버라이드 문법](https://hydra.cc/docs/1.3/advanced/override_grammar/basic/) · [탭 자동 완성](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/tab_completion/) |
| 다중 실행과 탐색 | `-m`으로 여러 설정 조합을 실행한다. 기본 런처는 로컬에서 순차 실행한다. Optuna를 쓰려면 플러그인을 설치하고 학습 함수에서 최적화 지표를 반환한다. [다중 실행](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/multi-run/) · [Optuna Sweeper](https://hydra.cc/docs/1.3/plugins/optuna_sweeper/) |
| 출력 폴더와 작업 경로 | 프로젝트가 실행별 폴더를 확보한다. `hydra.job.chdir: false`를 유지한다. `data/raw/`는 기존 작업 경로를 기준으로 읽는다. [공통 설정](../../../../configs/common.yaml) · [Hydra 작업 경로](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/working_directory/) |
| 설정 스냅샷 | `.hydra/` 자동 저장을 끈다. 프로젝트가 `config.yaml`과 `overrides.yaml`을 쓴다. Hydra 내부 설정을 담는 `hydra.yaml`은 생략한다. [Hydra 스냅샷](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/working_directory/) |
| 자동 로깅 | Hydra의 `job_logging`과 `hydra_logging`을 끈다. 학습 메시지는 프로젝트의 `train.log`에 기록한다. [Hydra 로깅 설정](https://hydra.cc/docs/1.3/configure_hydra/logging/) |
| 설정 기반 객체 생성 | 출력 설정과 독립된 기능이다. 현재 로거는 `make_loggers()`로 생성한다. `_target_`을 쓰려면 `instantiate()`를 연결한다. [학습 코드](../../../../scripts/train.py) · [Hydra 객체 생성](https://hydra.cc/docs/1.3/advanced/instantiate_objects/overview/) |
| 런처 플러그인 | Joblib이나 Slurm을 연동할 수 있다. 병렬 실행에서 GPU 배정과 폴더 충돌을 검증한다. 원격 실행에서 학습 입력·출력과 MLflow 서버 접근을 확인한다. [Hydra 런처](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/multi-run/#launcher) · [Submitit](https://hydra.cc/docs/1.3/plugins/submitit_launcher/) |

### CLI 변경 이력

데이터 검사 전에 두 파일을 저장한다.

- `config.yaml`에 변수 참조를 해석한 최종 실행 설정을 쓴다.
- `overrides.yaml`에 Hydra의 `overrides.task` 목록을 쓴다.
  `train.batch=32`처럼 학습에 적용한 CLI 변경 문법을 보존한다.
  [Hydra 스냅샷 구현](https://github.com/hydra-ecosystem/hydra/blob/v1.3.8/hydra/core/utils.py#L162-L168)

### 스윕 출력 경로

`hydra.run.dir`은 단일 실행에 적용된다.
`-m`은 `hydra.sweep.dir`을 사용한다.
기본 Sweeper는 스윕 폴더에 `multirun.yaml`을 쓴다.
[Hydra 출력 경로](https://hydra.cc/docs/1.3/configure_hydra/workdir/) · [기본 Sweeper 구현](https://github.com/hydra-ecosystem/hydra/blob/v1.3.8/hydra/_internal/core_plugins/basic_sweeper.py#L149-L152)

학습 설정의 `hydra.sweep.dir`은 `outputs/sweeps/<스윕 ID>/`로 지정한다.
스윕 ID는 `-m` 호출마다 고유하게 정한다.
기본 런처에서는 `hydra.sweep.subdir`을 빈 문자열로 지정한다.
Hydra는 각 작업의 출력 경로로 같은 스윕 폴더를 사용한다.
[Hydra 출력 폴더 생성 구현](https://github.com/hydra-ecosystem/hydra/blob/v1.3.8/hydra/core/utils.py#L109-L137)

개별 학습은 기존 실행명 규칙으로 `outputs/runs/<task>/`에 쓴다.
MLflow에는 개별 학습의 실행명과 폴더 경로를 기록한다.

빈 출력 폴더에서 `-m train.batch=16,32`를 실행할 때의 구조다.

```text
outputs/
├── sweeps/<스윕 ID>/
│   └── multirun.yaml        # 스윕 전체 설정
└── runs/detect/
    ├── train/               # batch=16
    └── train-2/             # batch=32
```

각 학습 폴더에 `train.log`를 하나씩 둔다.
각 학습의 `overrides.yaml`에는 해당 학습에 적용한 값을 쓴다.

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
| 학습 데이터 검사 실패 | `train.log`에서 오류를 찾는다. 같은 폴더에서 `config.yaml`과 `overrides.yaml`을 연다. |
| 짧은 학습 성공 | 검사와 학습 메시지를 한 `train.log`에서 찾는다. 각 메시지가 한 번씩 기록된다. |
| MLflow를 켠 학습 | MLflow 이름과 폴더 이름이 같다. 폴더 경로 태그가 실제 경로와 일치한다. 두 곳의 `config.yaml` 값이 같다. |
| 새 학습 3회 | `detect/train/`, `detect/train-2/`, `detect/train-3/`에 각각 저장한다. |
| `name=baseline`으로 학습 2회 | `detect/baseline/`과 `detect/baseline-2/`에 저장한다. MLflow 표시 이름도 폴더 이름과 일치한다. |
| `resume=true name=train-2` | `detect/train-2/train.log` 끝에 재개 기록이 추가된다. |
| `tracking=none` | MLflow 서버 없이 학습한다. 로컬 설정과 학습 지표를 확인한다. |
| 같은 이름으로 학습 2개 동시 시작 | 실행마다 다른 폴더에 저장한다. |
| `-m train.batch=16,32` | 스윕 폴더에 `multirun.yaml`을 쓴다. 그 아래에 작업 번호별 폴더를 만들지 않는다. 각 학습 폴더에 `train.log`가 하나 있다. `overrides.yaml`의 배치 값이 해당 학습의 `config.yaml`과 같다. |
