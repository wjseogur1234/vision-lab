---
type: spec
version: "0.3.0-draft.12"
tags: [training, logging, hydra, mlflow, dvc]
phase: [1]
sources: ["wiki/specs/training/training-architecture.md", "wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/specs/adr/adr-0004-short-run-dataset-names.md", "wiki/specs/adr/adr-0006-mlflow-experiment-names.md", "wiki/specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md", "wiki/GLOSSARY.md"]
created: 2026-12-04
updated: 2026-12-19
---

# 학습 실행 기록 설계

각 학습 실행의 로그와 설정을 한 폴더에서 확인한다.
데이터 검사에서 실패해도 오류와 설정을 찾을 수 있어야 한다.
실행 상태의 기준 기록은 로컬의 `run.json`이다.
실행 간 지표와 설정은 MLflow에서 비교한다.
1차 구현은 사용자 1명과 GPU 1대를 기준으로 한다.
MLflow는 현재 SQLite 구성을 사용한다.
전처리 기록 경로는 별도 설계 항목으로 둔다.
[현재 학습 기록 형식](training-architecture.md#현재-학습-실행의-기록-형식)

1차 규격 `0.1.0`은 W9 검증 후 발행했다.
2차 규격 `0.2.0`은 2026-12-06에 발행했다.
`0.3.0-draft.1`은 스모크 결과 루트를 반영한 초안이다.
[W9 검증 결과](../../plans/phase_1/tracking/training-logging-plan.md#54-실행-결과-2026-12-05) · [2차 검증 결과](#2차-검증-결과) · [MLflow 기록 규격](../tracking/mlflow-tracking-spec.md)

> [!note] 갱신됨 (2026-12-12)
> [실행과 시도](../../GLOSSARY.md#학습과-실험-기록)를 구분한다.
> 재개하면 실행 ID는 유지하고 시도 기록만 추가한다.
> 호환성 표와 1·2차 검증 기록은 각 시점의 이름을 유지한다.

> [!note] 2차 구현
> 실행 폴더 이름과 데이터셋 태그 규칙을 바꿨다. [ADR-0004](../adr/adr-0004-short-run-dataset-names.md)
> 이전 규격과의 차이는 [호환성 기준](#호환성-기준)의 2차 표에 있다.

> [!note] 경로 변경 이력
> 2026-12-07에는 학습과 스모크 결과 루트를 분리했다.
> 2026-12-11에는 [ADR-0011](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md)에 따라 실행 유형별로 모았다.

## 학습 결과 폴더 이름

기본 결과 루트는 `outputs/runs/detect/train/`이다.
스모크 학습은 `outputs/runs/detect/smoke/`에 기록한다.
번호는 결과 루트마다 따로 매긴다. 999 다음은 1000이다.
[실행 이름 규칙](../tracking/mlflow-tracking-spec.md#4-run-이름-규칙)

```text
outputs/runs/detect/
├── train/
│   └── run-002__yolox-s__finetuning-vanilla_finetune__all640/
│       ├── run.json            # 실행 ID, 시도 상태, MLflow 연결
│       ├── execution.log       # 데이터 검사, 초기화, 예외, 종료
│       ├── train.log           # LibreYOLO 학습 로그
│       ├── config.yaml         # 최초 학습의 설정
│       ├── overrides.yaml      # 최초 학습의 CLI 변경 내역
│       ├── train_config.initial.yaml  # 최초 학습에 적용된 설정
│       ├── train_config.yaml   # LibreYOLO가 쓴 학습 설정
│       ├── metrics.jsonl       # 에폭별 지표
│       ├── status.json         # LibreYOLO 학습 상태
│       └── weights/
│           ├── best.pt
│           └── last.pt
└── smoke/
    └── run-001__yolox-s__smoke/
```

- `name=baseline`이면 기본 학습은 `outputs/runs/detect/train/baseline/`에 쓴다.
- `baseline/`이 있으면 `baseline_2/`에 쓴다.
- 재개는 사용자가 지정한 기존 실행 폴더에 이어서 쓴다.

결과 루트는 학습 설정의 `project`로 정한다.

```yaml
task: detect
project: outputs/runs/${task}/train
```

- [스모크 설정](../../../../configs/train/experiment/smoke.yaml)은 `project`를 `outputs/runs/${task}/smoke`로 바꾼다.
- `project`를 직접 지정하면 그 값을 결과 루트로 쓴다.
  `task` 폴더를 덧붙이지 않는다.
- 빈 이름은 결과 루트 안에서 찾는다.

자동 실행명에는 모델 이름이 들어간다. 원래 설정값은 아래 파일에서 확인한다.

| 파일 | 확인할 값 |
|---|---|
| `config.yaml` | `model.id`, `data` |
| `train_config.yaml` | `data`(데이터셋 YAML 경로), `size` |
| `status.json` | `model_family`, `model_size` |
| `run.json`, MLflow 태그 | `model`, `dataset`, `dataset_source` |

`status.json`과 `train_config.yaml`의 값은 2026-12-05 당시 실행 폴더에서 확인했다.

## 실행 식별

`run_name`은 폴더와 MLflow 화면에 표시할 이름이다.
새 학습 폴더를 확보하면 `run_id`에 UUID를 부여한다.
같은 폴더 이름을 다시 사용해도 새 UUID를 부여한다.
학습을 재개할 때는 기존 `run_id`를 유지한다.

학습 폴더의 `run.json`에 다음 정보를 기록한다.

| 항목 | 기록 기준 |
|---|---|
| `schema_version` | 초기 값은 `1`이다. |
| `run_id`, `run_name` | 프로젝트의 실행 ID와 표시 이름이다. |
| `task`, `run_dir` | 작업 종류와 저장소 루트 기준 상대 경로다. |
| `mlflow_run_id` | 학습과 재개에 쓰는 MLflow Run ID다. Run을 열기 전과 `tracking=none`에서는 `null`이다. |
| `execution` | 최초 시도의 시작·종료 시각, 상태, 실패 단계를 기록한다. |
| `resumes` | 재개 번호, 체크포인트 경로와 SHA-256, `start_epoch`를 기록한다. 시도별 `execution`과 `provenance`도 함께 둔다. |
| `sweep_id`, `hydra_job_num` | 최초 학습의 스윕 ID와 Hydra 작업 번호다. 단일 학습에서는 `null`로 둔다. |
| `provenance` | 최초 학습의 코드, 데이터, 가중치 출처다. |
| `source_run_id` | 이전 실행의 가중치로 신규 학습할 때 원래 실행의 ID다. 원래 실행 기록에서 ID를 읽을 수 있을 때만 쓴다. |

이 규격으로 기록한 실행만 재개할 수 있다.
`run.json`이 없는 기존 실행 폴더는 재개를 거부한다.

### 시도 상태

`vision-lab`은 시도 시작 시 `execution`을 기록한다.
최초 학습은 데이터 검사 전에 시작 시각을 쓴다.
재개는 폴더 잠금을 확보한 뒤 시작 시각을 쓴다.
시도가 끝나면 종료 시각과 결과를 쓴다.
상태는 `running`, `completed`, `failed`, `interrupted`다.
실패 단계는 데이터 검사, 학습 초기화, 학습, 종료 처리로 구분한다.
강제 종료로 종료 기록이 남지 않으면 잠금 상태와 함께 확인한다.
`status.json`은 LibreYOLO가 기록한다.
학습 진입 전의 실패는 `run.json`과 실행 로그에서 확인한다.
[LibreYOLO 상태 파일](https://www.libreyolo.com/docs/train/loggers#what-every-run-writes-anyway)

## 로컬 로그와 설정

Hydra로 실행 설정을 조합한다.
단일 학습의 날짜별 폴더는 비활성화한다.
Hydra의 `.hydra/` 자동 저장과 파일 로그를 비활성화한다.
[현재 Hydra 설정](../../../../configs/common.yaml)

### 실행 폴더 확보

설정을 조합한 뒤 데이터 검사 전에 실행 폴더를 확보한다.
`tracking=mlflow`이면 폴더를 확보하기 전에 MLflow 서버를 확인한다.
[신규 학습의 서버 확인](#신규-학습의-서버-확인)
기존 경로를 허용하지 않는 디렉터리 생성으로 이름을 확보한다.
경로 충돌 시 다음 번호로 다시 시도한다.
최초 설정, CLI 변경 내역, 실행 ID를 폴더에 기록한다.

프로젝트가 확보한 실행 폴더를 LibreYOLO에 전달한다.
해당 경로에 한해 LibreYOLO가 기존 폴더를 사용하도록 허용한다.
학습 폴더마다 `flock`으로 배타적 잠금을 확보한다.
재개 대상이 사용 중이면 즉시 재개를 거부한다.
잠금을 확보한 뒤 체크포인트와 실행 기록을 확인한다.
시도 기록부터 종료 처리까지 폴더의 배타적 잠금을 유지한다.
정상 종료와 예외 처리 뒤 잠금을 해제한다.
`run.json` 갱신은 같은 폴더의 임시 파일에 쓴다.
기록을 마치면 임시 파일로 `run.json`을 원자적으로 교체한다.
[LibreYOLO 출력 경로와 재개](https://www.libreyolo.com/docs/train/hyperparameters#output-checkpoints-and-stopping)

### 로그 보존과 기록 범위

같은 실행 폴더에 실행 로그와 학습 로그를 둔다.
데이터 검사 전에 `execution.log`를 연다.
프로젝트는 `execution.log`에 검사, 초기화, 예외, 종료를 기록한다.
LibreYOLO는 `train.log`에 학습 진행을 기록한다.
LibreYOLO 1.8.0은 신규 학습 시 기존 `train.log`를 삭제할 수 있다.
파일을 분리해 학습기 초기화 후에도 사전 검사 기록을 보존한다.
학습 진입 전에 실패하면 `execution.log`만 남을 수 있다.
[LibreYOLO 1.8.0 로그 처리 소스](https://github.com/LibreYOLO/libreyolo/blob/v1.8.0/libreyolo/training/artifacts.py)

LibreYOLO 로그는 프로젝트의 파일 핸들러에서 제외한다.
메인 프로세스가 받은 워커 오류와 예외의 스택 추적을 기록한다.
정상 종료와 예외 처리 시 프로젝트의 파일 핸들러를 닫고 제거한다.
다음 `-m` 작업은 새 실행 폴더의 로그 파일을 연다.
재개 번호와 진행 메시지는 기존 `execution.log`에 이어 쓴다.

데이터 검사에 실패하면 확보한 실행 폴더를 보존한다.
오류와 설정은 해당 폴더에서 확인한다.
아래 실패는 실행 폴더를 만들거나 바꾸기 전에 일어난다.
오류는 콘솔에서 확인한다.

- Hydra 설정 조합 실패
- 신규 학습의 MLflow 서버 확인 실패
- 재개 거부

### 재개 설정 이력

신규 학습은 설정에 지정한 초기 가중치를 사용한다.
재개 입력은 기존 실행 폴더 경로 하나다.
`resume`의 기본값은 `null`이다.

```bash
docker compose run --rm lab python scripts/train/run_training.py \
  resume="outputs/runs/detect/train/<중단된 실행의 폴더명>"
```

재개는 선택한 폴더의 `weights/last.pt`를 사용한다.
시도를 시작하기 전에 다음을 검사한다.
하나라도 맞지 않으면 재개를 거부한다.

1. 재개 호출에 `resume` 외의 오버라이드가 없다. 예외는 학습 연장 값 2개다(아래).
2. 선택한 폴더에 `run.json`, `config.yaml`, `weights/last.pt`가 있다.
3. 선택한 폴더의 저장소 루트 기준 상대 경로가 `run.json`의 `run_dir`과 같다.
4. 폴더 잠금을 확보할 수 있다.
5. LibreYOLO 버전이 최초 학습과 같다.
6. `mlflow_run_id`가 있으면 해당 MLflow Run을 조회할 수 있다.
7. `train.epochs`를 지정하면 저장된 값보다 크다.
   예외: 끝나지 않은 마지막 재개와 같은 값을 다시 지정하면 그 변경을 그대로 잇는다.
   값을 지정하지 않고 `resume`만 주어도 그 변경을 잇는다.
   다른 값을 지정하면 그 재개가 바꾸기 전의 값과 비교한다. 보존한 `best.pt` 기록은 그대로 잇는다.

검사를 통과하면 `resumes`에 시도를 추가하고 시작 시각을 쓴다.
그 뒤 LibreYOLO가 체크포인트를 읽지 못하면 실패로 기록한다.
남은 에폭이 없을 때도 실패로 기록한다.

#### 학습 연장

학습을 더 이어 갈 때는 `train.epochs`를 함께 지정한다.
조기 종료를 바꾸려면 `train.patience`를 지정한다.
두 값은 0 이상의 정수다. 다른 학습 인자는 받지 않는다.
중간에 멈춘 학습에도 지정할 수 있다.

```bash
docker compose run --rm lab python scripts/train/run_training.py \
  resume="outputs/runs/detect/train/<실행 폴더명>" train.epochs=100 train.patience=0
```

검사를 통과하면 학습 전에 다음을 처리한다.

1. `train.epochs`를 늘리고 직전 시도가 끝났으면 `weights/best.pt`를 `weights/checkpoint/best_e<이전 epoch>.pt`로 복사한다.
   - 같은 이름의 사본이 있으면 덮지 않는다.
   - 직전 시도가 끝나지 않았으면 복사하지 않는다. 그때의 `best.pt`는 이전 epoch까지 학습한 결과가 아니다.
   - 끝난 학습에 `best.pt`가 없으면 경고를 남긴다.
2. 시도 기록에 `config_changes`와 `archived_best`를 남기고 `run.json`에 쓴다.
   - `config_changes`의 예: `{"train.epochs": {"from": 50, "to": 100}}`
   - `archived_best`에는 보존한 사본의 경로와 SHA-256을 적는다. 보존하지 않았으면 `null`이다.
3. 그다음 `config.yaml`의 `train` 값을 바꾼다. 이후 재개도 새 값을 쓴다.
   - 임시 파일에 쓴 뒤 바꿔 넣는다. 중간에 끊겨도 이전 파일이 남는다.
   - 학습이 실패하면 같은 값을 다시 주거나 `resume`만 주어 재개한다. 이전 시도의 `config_changes`와 `archived_best`를 잇는다.
4. 같은 MLflow Run을 다시 연다. 바꾼 값을 tag로 남긴다.
   - 예: `resume.1.train.epochs = 50→100`
   - MLflow param은 바꿀 수 없다. 그래서 `epochs` param은 최초 값으로 남는다.

학습이 끝나면 최초 학습 설정과 LibreYOLO의 `train_config.yaml`을 비교한다.
재개하며 바꾼 값은 차이로 보지 않는다. 대신 그 값이 실제로 들어갔는지 확인하고, 다르면 경고한다.

LibreYOLO는 체크포인트의 epoch 다음부터 학습한다.
학습률 스케줄은 새 `epochs`를 기준으로 다시 계산한다.
그래서 연장을 시작할 때 학습률이 다시 오른다.
처음부터 100 epoch로 학습한 결과와 같지 않다.
조기 종료는 `(현재 epoch) - best_epoch >= patience`일 때 멈춘다.
`patience=0`이면 조기 종료를 끈다.

학습 조건은 선택한 폴더의 `config.yaml`로 다시 만든다.
`project`는 선택한 폴더의 상위 경로로 정한다.
`name`은 선택한 폴더 이름으로 정한다.
잠금을 확보한 폴더에만 `exist_ok=True`를 적용한다.
재개 호출에서 Hydra가 채운 기본값은 쓰지 않는다.
최초 배치 크기가 8이면 재개에서도 8을 유지한다.

LibreYOLO 1.8.0의 재개 인자 처리는 모델 계열마다 다르다.
`RESUME_RESTORES_TRAIN_ARGS` 계열은 호출에 없는 인자만 체크포인트에서 복원한다.
호출에 넣은 인자는 체크포인트 값보다 우선한다.
프로젝트 후보 중에는 YOLOX만 이 계열이다.
YOLO9과 D-FINE은 호출 인자를 그대로 쓴다.
[LibreYOLO 1.8.0 재개 인자 복원 소스](https://github.com/LibreYOLO/libreyolo/blob/v1.8.0/libreyolo/models/base/model.py)

프로젝트는 학습 인자를 모두 호출에 넣는다.
그래서 재개 호출의 Hydra 기본값이 최초 값을 덮어쓸 수 있다.
프로젝트가 `config.yaml`로 최초 인자를 다시 만들어 전달한다.
모델 계열마다 같은 방식으로 최초 인자를 전달한다.
실제 재개 동작은 W9에서 YOLOX-s로 확인했다.

> [!note] 갱신됨 (draft.12)
> draft.10과 draft.11은 "LibreYOLO가 체크포인트 설정을 적용하지 않는다"고 적었다.
> `trainer.py`만 보고 판단한 오류였다.
> 모델 계층의 `_resume_train_args`를 확인해 고쳤다. 결론인 "최초 인자를 다시 전달한다"는 같다.

LibreYOLO 버전을 검사하는 이유는 모델별 기본값 때문이다.
같은 인자라도 버전이 다르면 기본값이 달라질 수 있다.
재개 후 두 파일에서 실제 적용한 학습 조건을 비교한다.
비교 대상은 `train_config.yaml`과 `train_config.initial.yaml`이다.
`project`, `name`, `exist_ok`, `resume`은 학습 조건 비교에서 제외한다.
학습 조건이 다르면 실행 로그에 경고를 남긴다.

1차에서는 재개 시 설정 변경을 지원하지 않는다.
모델, 데이터셋, 분할 또는 학습 조건은 새 실행에서 변경한다.
같은 실행의 목표 에폭 변경은 후속 검토로 둔다.

### 재개를 거부한 뒤

재개를 거부해도 새 학습으로 자동 전환하지 않는다.
에폭 1부터 다시 시작해도 사용자가 알아채기 어렵기 때문이다.
재개 거부는 선택한 폴더의 파일을 바꾸지 않는다.
거부 사유와 다음 두 대안을 콘솔에 출력한다.

| 대안 | 명령 | 결과 |
|---|---|---|
| 처음부터 새 학습 | `resume` 없이 실행한다. | 새 폴더, 새 `run_id`, 새 MLflow Run을 만든다. |
| 이전 가중치로 새 학습 | `model.weights=<폴더>/weights/last.pt`로 실행한다. | 가중치만 이어받는다. 에폭과 옵티마이저 상태는 처음부터 시작한다. |

```bash
docker compose run --rm lab python scripts/train/run_training.py \
  model.weights="outputs/runs/detect/train/<이전 실행의 폴더명>/weights/last.pt"
```

두 번째 명령은 이전 가중치로 새 실행을 시작한다.
이전 실행과 같은 모델 구조를 선택한다.
`provenance`에 시작 가중치의 경로와 SHA-256을 기록한다.
`run.json`이 없는 기존 형식 폴더의 가중치도 이 방법으로 쓴다.
LibreYOLO는 학습 체크포인트를 모델 가중치로 읽을 수 있다.
[LibreYOLO 1.8.0 YOLOX 가중치 로드](https://github.com/LibreYOLO/libreyolo/blob/v1.8.0/libreyolo/models/yolox/model.py)

최초 학습에서 다음 설정 파일을 보존한다.

| 파일 | 기록할 값 |
|---|---|
| `config.yaml` | 변수 참조를 해석한 최초 Hydra 설정 |
| `overrides.yaml` | 최초 호출의 CLI 변경 내역 |
| `train_config.initial.yaml` | 초기화를 마친 학습기에 실제 적용된 설정 |

LibreYOLO는 학습을 시작할 때마다 `train_config.yaml`을 다시 쓴다.
그래서 최초 시도의 종료 처리에서 이 파일을 `train_config.initial.yaml`로 복사한다.
강제 종료로 복사하지 못했으면 첫 재개 전에 복사한다.
이 시점의 `train_config.yaml`은 아직 최초 시도의 파일이다.
[LibreYOLO 1.8.0 설정 저장 소스](https://github.com/LibreYOLO/libreyolo/blob/v1.8.0/libreyolo/training/trainer.py)

재개 시도 이력은 `run.json`의 `resumes`에 추가한다.
`start_epoch`에 실제로 시작한 에폭 번호를 기록한다.
학습기 초기화 전에 실패하면 `start_epoch`는 `null`이다.
[LibreYOLO 재개 규칙](https://www.libreyolo.com/docs/train/hyperparameters#resume) · [학습 시작 이벤트](https://www.libreyolo.com/docs/train/loggers#writing-a-callback)

## Hydra 기능 적용 범위

| 기능 | 1차 동작 |
|---|---|
| 설정 조합 | `defaults`로 모델·추적 도구·실험 설정을 조합한다. `${...}` 변수 참조를 유지한다. [학습 설정](../../../../configs/train/train.yaml) |
| CLI 오버라이드 | 값 수정, `+` 추가, `~` 삭제를 지원한다. 탭 자동 완성은 명령을 입력하는 셸에 설정한다. [오버라이드 문법](https://hydra.cc/docs/1.3/advanced/override_grammar/basic/) · [탭 자동 완성](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/tab_completion/) |
| 다중 실행 | 1차는 기본 런처의 로컬 순차 실행(`-m`)을 지원한다. [다중 실행](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/multi-run/) |
| 출력 폴더와 작업 경로 | 프로젝트가 실행별 폴더를 확보한다. `hydra.job.chdir: false`를 유지한다. `data/raw/`는 기존 작업 경로를 기준으로 읽는다. [공통 설정](../../../../configs/common.yaml) · [Hydra 작업 경로](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/working_directory/) |
| 설정 스냅샷 | `.hydra/` 자동 저장을 끈다. 프로젝트가 `config.yaml`과 `overrides.yaml`을 쓴다. Hydra 내부 설정을 담는 `hydra.yaml`은 생략한다. [Hydra 스냅샷](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/working_directory/) |
| 자동 로깅 | Hydra의 `job_logging`과 `hydra_logging`을 끈다. 실행 폴더의 [로그 보존과 기록 범위](#로그-보존과-기록-범위)를 따른다. [Hydra 로깅 설정](https://hydra.cc/docs/1.3/configure_hydra/logging/) |
| 설정 기반 객체 생성 | 출력 설정과 독립된 기능이다. 현재 로거는 `make_loggers()`로 생성한다. `_target_`을 쓰려면 `instantiate()`를 연결한다. [로거 생성 함수](../../../../src/tracking/train.py) · [Hydra 객체 생성](https://hydra.cc/docs/1.3/advanced/instantiate_objects/overview/) |

### CLI 변경 이력

신규 학습의 데이터 검사 전에 두 파일을 저장한다.

- `config.yaml`에 변수 참조를 해석한 최종 실행 설정을 쓴다.
- `overrides.yaml`에 Hydra의 `overrides.task` 목록을 쓴다.
  `train.batch=32`처럼 사용자가 요청한 CLI 변경 문법을 보존한다.
  [Hydra 스냅샷 구현](https://github.com/hydra-ecosystem/hydra/blob/v1.3.8/hydra/core/utils.py#L162-L168)

### 스윕 출력과 실패 처리

`hydra.run.dir`은 단일 실행에 적용된다.
`-m`은 `hydra.sweep.dir`을 사용한다.
기본 Sweeper는 스윕 폴더에 `multirun.yaml`을 쓴다.
[Hydra 출력 경로](https://hydra.cc/docs/1.3/configure_hydra/workdir/) · [기본 Sweeper 구현](https://github.com/hydra-ecosystem/hydra/blob/v1.3.8/hydra/_internal/core_plugins/basic_sweeper.py#L149-L152)

학습 설정의 `hydra.sweep.dir`은 `outputs/runs/detect/sweeps/<스윕 ID>/`다.
스윕 ID는 마이크로초를 포함한 실행 시각이다.
기본 런처에서는 `hydra.sweep.subdir`을 빈 문자열로 지정한다.
Hydra는 각 작업의 출력 경로로 같은 스윕 폴더를 사용한다.
[Hydra 출력 폴더 생성 구현](https://github.com/hydra-ecosystem/hydra/blob/v1.3.8/hydra/core/utils.py#L109-L137)

개별 학습은 1개씩 순서대로 실행한다.
스윕은 기본값인 `hydra.sweeper.max_batch_size: null`을 사용한다.
각 학습은 실행 번호 규칙으로 폴더를 하나씩 확보한다.
MLflow에는 개별 학습의 실행명과 폴더 경로를 기록한다.

빈 출력 폴더에서 `-m train.batch=16,32`를 실행할 때의 구조다.

```text
outputs/runs/detect/
├── sweeps/<스윕 ID>/
│   └── multirun.yaml
└── train/
    ├── run-001__yolox-s__finetuning-vanilla_finetune__person/  # batch=16
    └── run-002__yolox-s__finetuning-vanilla_finetune__person/  # batch=32
```

스모크 학습 스윕은 `outputs/runs/detect/smoke/`에 기록한다.
각 학습 폴더에 해당 작업의 로그를 보존한다.
각 학습의 `overrides.yaml`에는 해당 학습에 적용한 값을 쓴다.
각 학습의 `run.json`에 스윕 ID와 작업 번호를 쓴다.

실행 폴더를 확보한 작업은 실패 시 `run.json`에 상태와 단계를 쓴다.
작업의 잠금과 로그 핸들러를 정리한다.
추적 세션을 사용했으면 해당 작업의 세션도 정리한다.
학습 함수의 예외를 Hydra에 전달하고 나머지 작업을 계속한다.
스윕 종료 코드는 모두 성공하면 `0`이다.
한 작업이라도 실패하면 나머지 작업을 끝낸 뒤 `1`을 반환한다.
Hydra 설정 조합 실패나 사용자 중단은 스윕을 종료할 수 있다.
[Hydra 기본 런처](https://github.com/hydra-ecosystem/hydra/blob/v1.3.8/hydra/_internal/core_plugins/basic_launcher.py#L57-L77) · [스윕 결과 처리](https://github.com/hydra-ecosystem/hydra/blob/v1.3.8/hydra/_internal/core_plugins/basic_sweeper.py#L154-L170)

## MLflow 연결

최종 실행명을 MLflow Run 이름으로 쓴다.
프로젝트 `run_id`와 `run_dir`을 MLflow 태그로 기록한다.
MLflow Run을 열면 발급된 ID를 `run.json`에 기록한다.
재개 시 `mlflow_run_id`로 같은 MLflow Run을 다시 연다.
`run.json`에서 각 재개의 시작 에폭과 결과를 확인한다.
스모크 학습은 로컬 전용이다. `tracking=mlflow`를 지정하면 중단한다.
[MLflow 기록 규격](../tracking/mlflow-tracking-spec.md)

### 신규 학습의 서버 확인

`tracking=mlflow`이면 폴더를 확보하기 전에 서버를 확인한다.

| 항목 | 기준 |
|---|---|
| 확인 대상 | `<tracking.uri>/health` |
| 대기 시간 | 요청당 5초 |
| 재시도 | 하지 않는다 |
| 실패 시 | 학습을 시작하지 않는다. 실행 폴더를 만들지 않는다. 종료 코드는 `1`이다. |
| 안내 | 서버 시작 명령과 `tracking=none` 실행을 콘솔에 출력한다. |

[MLflow 서버 상태 확인 경로](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/server/__init__.py)

실패한 확인이 실행 폴더 이름을 차지하지 않도록 폴더 확보 전에 확인한다.
서버 장애는 실행이 아닌 환경의 문제다.
`-m`에서는 작업마다 확인한다.
확인에 실패한 작업은 실패로 처리하고 다음 작업을 계속한다.

확인 뒤 학습 중에 서버가 멈추는 경우는 막지 않는다.
LibreYOLO가 로거를 끄고 학습을 계속한다.
MLflow 지표에 빈 구간이 생긴다.
오류는 `execution.log`에서 확인한다.
확인을 통과했지만 Run을 열지 못하면 `mlflow_run_id`는 `null`로 남는다.
이 경우에도 오류를 `execution.log`에 남긴다.

### 재개 시 로거 동작

LibreYOLO 1.8.0의 `MLflowLogger`는 재개를 구분하지 않는다.
시작할 때 늘 새 Run을 열고 학습 설정 전체를 파라미터로 기록한다.
종료할 때 `train_config.yaml`과 `best.pt`를 올린다.
[LibreYOLO 1.8.0 MLflow 로거 소스](https://github.com/LibreYOLO/libreyolo/blob/v1.8.0/libreyolo/training/loggers/mlflow_logger.py)

MLflow는 같은 Run의 파라미터 값 변경을 거부한다.
로거 예외가 나면 LibreYOLO는 그 로거만 끄고 학습을 계속한다.
그러면 재개 구간이 MLflow에 남지 않는다.
[MLflow 파라미터 규칙](https://mlflow.org/docs/latest/api_reference/rest-api.html#log-batch)

그래서 `TaggedMLflowLogger`는 재개 시 다음처럼 동작한다.

| 시점 | 신규 학습 | 재개 |
|---|---|---|
| 시작 | 새 Run을 연다. 파라미터, 태그, `config.yaml`, `train_config.yaml`을 기록한다. | `mlflow_run_id`로 기존 Run을 연다. 파라미터, 태그, 설정 파일은 최초 값을 유지한다. |
| 에폭 종료 | 지표를 기록한다. | 지표를 기록한다. |
| 종료 | `train_config.yaml`, `metrics.jsonl`, `best.pt`를 올린다. | `metrics.jsonl`, `best.pt`만 올린다. |

MLflow Run ID가 있으면 재개 전에 해당 Run을 조회한다.
서버 상태를 확인한 뒤 Run을 조회한다.
각 요청의 대기 시간은 5초다. 재시도는 하지 않는다.
조회에 실패하면 재개를 거부한다.
서버가 꺼져 있으면 프로젝트 루트에서 서버를 시작한다.

```bash
docker compose up -d mlflow
```

서버에서 Run을 조회할 수 있게 되면 재개한다.
저장된 MLflow Run ID가 `null`이면 재개 기록은 로컬에만 남긴다.
MLflow 기록 오류는 `execution.log`에서 확인한다.

### 지표와 아티팩트 범위

최초 학습과 재개의 지표를 같은 MLflow Run에 이어 쓴다.
아래 설명은 에폭별 학습 지표에 적용한다.
시간 간격으로 수집하는 시스템 지표는 [MLflow 기록 규격 5.1절](../tracking/mlflow-tracking-spec.md#51-params와-metrics)을 따른다.
재개 에폭은 `last.pt`에 기록된 에폭 다음부터 시작한다.
예를 들어 MLflow에는 12에폭까지 지표가 남을 수 있다.
`last.pt`가 10에폭이면 11에폭부터 다시 학습한다.
1차에서는 MLflow의 중복 에폭 기록을 허용한다.
재개 시작 에폭 11은 `run.json`의 `resumes`에서 확인한다.
LibreYOLO의 `metrics.jsonl`은 원본 그대로 보존한다.
LibreYOLO 1.8.0은 재개 시 이 파일에 줄을 덧붙인다.
체크포인트 이후 에폭의 줄은 지우지 않는다.
[LibreYOLO 1.8.0 지표 파일 소스](https://github.com/LibreYOLO/libreyolo/blob/v1.8.0/libreyolo/training/artifacts.py)

아티팩트 경로와 업로드 옵션은 MLflow 기록 규격을 따른다.
파일은 Run 아티팩트의 최상위에 올린다.
[MLflow 기록 규격 5.3절](../tracking/mlflow-tracking-spec.md#53-artifacts)

| 아티팩트 | 범위 |
|---|---|
| `config.yaml` | 최초 학습의 Hydra 설정. 재개 시 다시 올리지 않는다. |
| `train_config.yaml` | 최초 학습의 유효 학습 설정. 재개 시 다시 올리지 않는다. |
| `metrics.jsonl` | 마지막 시도 종료 시점의 로컬 지표 원본. 중복 에폭이 있을 수 있다. |
| `best.pt` | 마지막 시도 종료 시점의 실행 폴더 최고 성능 가중치. |

## 데이터와 가중치 출처

전체 Git 커밋 SHA, 브랜치, 작업 트리 수정 여부를 기록한다.
데이터셋 이름, 분할 파일 해시, LibreYOLO 버전을 기록한다.
MLflow 태그에는 최초 학습의 출처를 기록한다.
재개 시 코드와 데이터 출처를 다시 수집한다.
사용한 가중치는 해당 시도의 체크포인트로 식별한다.
원본 데이터는 원본 폴더 이름으로 식별한다.
값은 `metadata.yaml`의 `dataset_folder`에서 읽는다.
가공 데이터 내용은 DVC 포인터의 md5로 식별한다.
[필수 태그](../tracking/mlflow-tracking-spec.md#52-필수-tags)
DVC는 가공 데이터, 데이터셋 YAML, 초기 가중치의 버전을 관리한다.
[DVC 추적 대상](../data/dvc-tracking.md)

작업 트리가 변경된 경우 Git 커밋만으로 같은 코드를 복원할 수 없다.
재현이 필요한 실행은 커밋된 코드로 실행하거나 변경 내역을 보관한다.

## 호환성 기준

아래 표는 각 규격을 도입할 당시의 동작이다. 현재 경로는 [학습 결과 폴더 이름](#학습-결과-폴더-이름)을 따른다.

아래 표는 이전 규격에서 1차 규격으로 바뀐 항목이다.
명령과 기록 방식은 관련 문서에도 적용했다.
[MLflow 기록 규격](../tracking/mlflow-tracking-spec.md) · [학습 구조](training-architecture.md)

| 항목 | 이전 규격 | 1차 규격 | 영향 |
|---|---|---|---|
| 결과 경로 | `outputs/runs/<실행명>/` | `outputs/runs/detect/<실행명>/` | 이전 형식은 보존한다. 체크포인트를 초기 가중치로 쓸 수 있다. |
| 실행명 | `<모델>_<데이터셋>`, 겹치면 `-vN` | 같다 | 없다. |
| 재개 명령 | `resume=true` (불리언) | `resume=<실행 폴더 경로>` | `resume=true`는 설정 오류가 된다. |
| 재개 시 MLflow | 새 Run을 연다 | 기존 Run을 다시 연다 | 기존 Run의 재개 이력은 바뀌지 않는다. |
| 서버가 꺼진 채 `tracking=mlflow` 신규 학습 | 재시도 후 MLflow 없이 학습할 수 있었다 | 서버 확인이 실패하면 코드 `1`로 종료한다 | 서버를 켜거나 `tracking=none`을 지정한다. |
| `git_commit` 태그 | 짧은 해시 | 전체 SHA | 기존 Run과 비교할 때 `tags.git_commit LIKE '<짧은 해시>%'`로 찾는다. |
| 태그 추가 | 없음 | `run_id`, `run_dir` | 기존 Run에는 두 태그가 없다. |
| 아티팩트 경로 | Run 최상위 | 같다 | 없다. |
| 로컬 기록 파일 | LibreYOLO 파일만 | `run.json`, `execution.log`, 설정 3개 추가 | 기존 폴더에는 없다. |

아래 표는 2차 구현에서 바뀐 항목이다.
[ADR-0004](../adr/adr-0004-short-run-dataset-names.md)

| 항목 | 1차 규격 | 2차 규격 | 영향 |
|---|---|---|---|
| 기본 실행명 | `<모델>_<데이터셋>` | `run-<번호 3자리>` | 기존 폴더는 그대로 재개할 수 있다. |
| 이름 반복 접미사 | `-v2`, `-v3` | 사용자 지정 이름에만 `_2`, `_3` | 기본명은 번호가 올라서 겹치지 않는다. |
| Experiment | `ped/aihub101/phase1` | `person` | 기존 Run은 이전 experiment에 남는다. 재개한 Run도 이전 experiment에 기록된다. |
| 데이터셋 이름 | `aihub101-ped-v2` | `person-v3` | 기존 데이터셋과 DVC 기록은 그대로 둔다. |
| 태그 추가 | 없음 | `dataset_source`, `dataset_hash` | 기존 Run에는 두 태그가 없다. |

아래 표는 2026-12-07에 바뀐 항목이다.
[ADR-0005](../adr/adr-0005-processed-dataset-names.md) · [ADR-0006](../adr/adr-0006-mlflow-experiment-names.md) · [MLflow 기록 규격](../tracking/mlflow-tracking-spec.md)

| 항목 | 2차 규격 | 2026-12-07 | 영향 |
|---|---|---|---|
| Experiment | `person` | `person-detection` | 기존 Run은 `person`에 남는다. 재개한 Run도 `person`에 기록된다. |
| 데이터셋 이름 | `person-v3`, `person-v3-mini` | `person`, `person-mini` | 기존 Run의 `dataset` 태그는 이전 이름이다. |
| 스모크 결과 루트 | `outputs/runs/detect/` | `outputs/smoke/` | 이전 스모크 폴더는 옮기지 않는다. 번호는 루트마다 따로 매긴다. |
| 스모크 기본 추적 | `mlflow` | `none` | 일반 스모크는 MLflow 서버 없이 실행한다. |
| 시스템 지표 | 수집하지 않음 | `tracking.log_system_metrics=true` | 이 키가 없는 이전 실행은 재개해도 수집하지 않는다. |

## 구현 순서

아래는 1·2차 구현 당시의 파일 이름과 작업 순서다.
현재 진입점은 [`scripts/train/run_training.py`](../../../../scripts/train/run_training.py)다.

1. 실행 폴더 확보, `flock`, `run.json` 기록을 구현한다.
2. 최초 설정 저장, 실행 로그 보존, 신규 학습의 서버 확인을 구현한다.
3. 재개 전 검사, 기존 설정 복원, 같은 MLflow Run으로 재개를 구현한다.
4. 스윕 작업별 기록과 종료 코드 처리를 구현한다.
5. 검증 후 승인된 항목을 MLflow 규격에 반영한다.

작업 단위, 바꿀 파일, 진행 현황은 [구현 계획](../../plans/phase_1/tracking/training-logging-plan.md)에 적는다.

[train.pipeline](../../../../src/train/pipeline.py)이 학습 순서를 제어한다.
학습 호출, MLflow 연결, 출처 수집은 기존 모듈에서 담당한다.
`tracking.rundir`는 폴더를 잠그고 `run.json`을 읽고 쓴다.
[tracking.session](../../../../src/tracking/session.py)은 시도 상태와 실행 로그를 관리한다.
[train.resume](../../../../src/train/resume.py)은 잠금을 유지하며 재개 조건을 확인한다.
[tracking.config_diff](../../../../src/tracking/config_diff.py)의 `differing_keys`로 설정의 변경 키를 찾는다.

### 2차 구현 범위

[ADR-0004](../adr/adr-0004-short-run-dataset-names.md)의 결정을 구현한다.

1. `configs/train/tracking/mlflow.yaml`의 experiment를 `person`으로 바꾼다.
2. `configs/train/train.yaml`의 `name` 기본값과 `src/training/rundir.py`에 실행 번호 규칙을 넣는다.
3. `src/training/provenance.py`에 `dataset_source`, `dataset_hash` 태그를 넣는다.
4. `person-v3`를 만든 뒤 `configs/train/experiment/*.yaml`의 `data`를 바꾼다.
5. 실행명과 출처 태그를 검증한다. [2차 검증 결과](#2차-검증-결과)

### 후속 범위

- 동시 실행과 동시 재개를 별도 검증한다.
- `metrics.jsonl`과 MLflow의 중복 에폭 처리 방식을 검토한다.
- DVC 입력별 포인터와 일치 상태를 기록한다.
  불일치·미추적·확인 불가를 구분한다.
  DVC 불일치는 기록하고 학습은 계속한다.
  포인터 해시와 실제 가중치 SHA-256을 구분한다.
- 원격 저장소를 설정한 뒤 빈 작업 공간에서 DVC 복원을 검증한다.
- Optuna, Joblib, Slurm은 사용할 때 연동한다.

## 1차 검증 기준

이 표는 1차 규칙(`<모델>_<데이터셋>`, `-vN`)으로 검증한 기준이다.
2차 규칙의 기준은 [2차 검증 기준](#2차-검증-기준)에 있다.

| 실행 조건 | 확인할 결과 |
|---|---|
| 같은 조건으로 신규 학습 3회 | `detect/` 아래에 폴더 3개가 생긴다. 두 번째는 기본명에 `-v2`, 세 번째는 `-v3`를 붙인다. 각 폴더의 `run_id`는 다르다. |
| 데이터 검사 실패 | `execution.log`와 설정을 보존한다. `run.json`에 실패 단계와 종료 시각이 있다. |
| 짧은 학습 성공 | 검사 로그는 `execution.log`에 남는다. 학습 로그는 `train.log`에 남는다. 최초 설정 세 파일을 보존한다. |
| 학습 초기화 실패 | 실패를 기록한다. 잠금과 프로젝트 파일 핸들러를 해제한다. |
| MLflow를 켠 학습 | 표시 이름이 폴더 이름과 같다. `run_id`와 `run_dir` 태그가 `run.json`과 일치한다. |
| `tracking=none` | 로컬 설정과 지표를 기록한다. MLflow Run ID는 `null`이다. |
| 서버가 꺼진 채 `tracking=mlflow` 신규 학습 | 서버 확인을 재시도하지 않는다. 코드 `1`로 끝난다. 실행 폴더를 만들지 않는다. 콘솔에 두 대안을 출력한다. |
| 서버가 꺼진 채 `tracking=none` 신규 학습 | 서버를 확인하지 않고 학습한다. |
| 배치 크기 8로 시작한 학습 재개 | 기존 설정과 `run_id`, `mlflow_run_id`를 유지한다. `last.pt`의 다음 에폭부터 학습한다. 배치 크기는 8이다. |
| 재개 후 설정 비교 | 두 설정 파일의 학습 조건이 같다. 실행 제어 값은 별도로 확인한다. |
| `name=baseline`으로 만든 `baseline-v2/` 재개 | `baseline-v2/weights/last.pt`를 사용한다. 기록도 `baseline-v2/`에 이어 쓴다. |
| 폴더를 이동하거나 이름을 바꾼 뒤 재개 | 선택한 경로가 `run_dir`과 다르므로 거부한다. 기존 결과를 보존한다. |
| MLflow를 켠 학습 재개 | 같은 Run에 지표가 이어진다. 파라미터 오류가 없다. Run의 `config.yaml`과 `train_config.yaml`은 최초 파일이다. |
| 저장된 MLflow Run 조회 실패 | 재개를 거부한다. 체크포인트와 `run.json`을 바꾸지 않는다. |
| 같은 Run에서 에폭 재실행 | MLflow의 중복 에폭을 보존한다. `run.json`에 재개 시작 에폭을 기록한다. |
| `resume`과 다른 오버라이드를 함께 지정 | 재개를 거부한다. 최초 설정과 체크포인트를 보존한다. |
| 최초 학습과 LibreYOLO 버전이 다른 재개 | 재개를 거부한다. |
| `run.json` 또는 `last.pt`가 없는 폴더 재개 | 재개를 거부한다. 폴더의 파일을 바꾸지 않는다. 콘솔에 두 대안을 출력한다. 새 학습으로 전환하지 않는다. |
| LibreYOLO가 읽지 못하는 체크포인트로 재개 | `resumes`에 실패 단계를 기록한다. 새 학습으로 전환하지 않는다. |
| `model.weights=<폴더>/weights/last.pt`로 신규 학습 | 새 폴더와 새 `run_id`, 새 MLflow Run을 만든다. 에폭 1부터 학습한다. `provenance`에 시작 가중치의 경로와 SHA-256이 있다. |
| 스윕의 모든 작업 성공 | 작업마다 폴더 하나를 만든다. 스윕 ID는 같고 작업 번호는 다르다. 종료 코드는 `0`이다. |
| 스윕 중 한 작업 실패 | 실패 상태를 기록한다. 이후 작업의 로그를 해당 폴더에 쓴다. 모두 처리한 뒤 종료 코드는 `1`이다. |

### W9 검증 결과

`lab`에서 pytest 51개가 통과했다.
RTX 5070 Ti에서 YOLOX-s 신규 학습과 재개를 확인했다.
배치 크기 8을 유지하고 2에폭부터 이어 갔다.
같은 MLflow Run에 1~3에폭 지표가 남았다.
중단 전에 올린 최초 설정 두 파일도 보존됐다.
서버 장애 시 신규 학습과 재개는 코드 `1`로 끝났다.
스윕은 첫 작업이 실패해도 다음 작업을 마쳤다.
스윕 종료 코드는 실패가 있으면 `1`, 모두 성공하면 `0`이었다.

이번 재개에서는 중복 에폭을 관찰하지 못했다.
SIGINT 중단·재개는 `train.workers=0`으로 확인했다.
워커를 띄운 첫 시험은 45초 안에 끝나지 않았다.
[W9 시험 조건과 결과](../../plans/phase_1/tracking/training-logging-plan.md#54-실행-결과-2026-12-05)

## 2차 검증 기준

[ADR-0004](../adr/adr-0004-short-run-dataset-names.md)의 이름 규칙과 출처 태그를 확인한다.

| 실행 조건 | 확인할 결과 |
|---|---|
| 빈 결과 루트에서 신규 학습 3회 | `run-001/`, `run-002/`, `run-003/`이 생긴다. 각 폴더의 `run_id`는 다르다. |
| `run-001/`과 `run-005/`만 있는 결과 루트에서 신규 학습 | `run-006/`을 만든다. 빈 번호를 채우지 않는다. |
| `run-999/`가 있는 결과 루트에서 신규 학습 | `run-1000/`을 만든다. |
| `name=baseline` 신규 학습 2회 | `baseline/`, `baseline_2/`가 생긴다. |
| `name=baseline`으로 만든 `baseline_2/` 재개 | `baseline_2/weights/last.pt`를 사용한다. 기록도 `baseline_2/`에 이어 쓴다. |
| 스윕 `-m train.batch=16,32` | 작업마다 다음 번호의 `run-<번호>/`를 확보한다. |
| MLflow를 켠 신규 학습 | experiment가 `person`이다. 표시 이름이 폴더 이름과 같다. |
| `metadata.yaml`에 `dataset_folder`가 있는 데이터셋 | `dataset_source` 태그가 원본 폴더 이름과 같다. |
| DVC 포인터가 있는 데이터셋 | `dataset_hash` 태그가 포인터 md5의 앞 12자리와 같다. |
| DVC 포인터가 없는 데이터셋 | `dataset_hash` 태그가 `unknown`이다. 학습은 계속한다. |
| 1차 규칙으로 만든 기존 폴더 재개 | 기존 폴더와 기존 MLflow Run에 이어 쓴다. 이름을 바꾸지 않는다. |

## 2차 검증 결과

2026-12-06에 `lab`에서 전체 단위 테스트 70개가 통과했다.
통합 검증은 `outputs/verification/naming-v2/`를 사용했다.
[데이터 생성과 통합 검증 절차](../../plans/phase_1/tracking/training-naming-plan.md)

| 검증 기준 | 방법 | 관찰 결과 |
|---|---|---|
| 1. 자동 번호와 실행 ID | 단위·GPU 학습 | 빈 루트에서 3회 호출해 `run-001`~`003`과 서로 다른 UUID를 확인했다. GPU 학습에서도 번호가 증가했다. |
| 2. 빈 번호 | 단위 | `run-001`, `run-005`가 있으면 `run-006`을 만들었다. |
| 3. 네 자리 번호 | 단위 | `run-999` 다음 폴더는 `run-1000`이었다. |
| 4. 지정 이름 충돌 | GPU 학습 | `name=baseline`으로 두 번 실행했다. `baseline/`과 `baseline_2/`가 각각 생겼다. |
| 5. 접미사가 붙은 폴더 재개 | CPU 학습·MLflow 조회 | `baseline_2/weights/last.pt`로 에폭 2에서 재개했다. 같은 MLflow Run의 `train/loss`에 스텝 1·2가 남았다. |
| 6. 스윕 번호 | GPU·CPU 학습 | 배치 8·16은 `run-003`, `run-004`를 사용했다. 별도 루트에서 배치 16·32도 확인했다. |
| 7. experiment와 표시 이름 | MLflow 조회 | `person`에서 로컬 폴더와 같은 표시 이름을 확인했다. 로컬 UUID와 `run_id` 태그도 일치했다. |
| 8. 원본 폴더 | 데이터·MLflow 조회 | `dataset_source`가 기준 데이터와 mini 각각의 `metadata.yaml` 값과 일치했다. |
| 9. DVC 포인터 있음 | 기준 데이터로 시작 | 로컬과 MLflow의 `dataset_hash`가 `90fe349bf4e4`였다. 태그를 확인한 후 학습을 중단했다. |
| 10. DVC 포인터 없음 | mini 학습 | `dataset_hash=unknown`으로 한 에폭을 마쳤다. |
| 11. 1차 이름 재개 | 단위 | `detect/yolox-s_aihub101-ped-v2/` 형식의 테스트 폴더에서 기존 경로와 MLflow ID를 사용했다. |

추가로 `tracking=none` 학습도 확인했다.
`run-005/`의 로컬 상태는 `completed`였다.
MLflow에서 이 실행의 UUID로 조회한 결과는 0건이었다.
