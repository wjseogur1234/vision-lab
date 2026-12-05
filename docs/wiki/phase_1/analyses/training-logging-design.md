---
type: analysis
version: "0.1.0-draft.8"
tags: [training, logging, hydra, mlflow, dvc]
sources: ["wiki/phase_1/analyses/training-architecture.md", "wiki/requirements/mlflow-tracking-spec.md"]
created: 2026-12-04
updated: 2026-12-05
---

# 전처리·학습 실행 기록 설계 (초안)

각 학습 실행의 로그와 설정을 한 폴더에서 확인한다.
데이터 검사에서 실패해도 오류와 설정을 찾을 수 있어야 한다.
실행 간 지표와 설정은 MLflow에서 비교한다.
전처리 기록 경로는 별도 설계 항목으로 둔다.
[현재 학습 기록 형식](training-architecture.md#현재-학습-실행의-기록-형식)

이 문서는 학습 기록의 변경 제안이다.
변경을 승인하고 적용할 때까지 현행 규격을 따른다.
[현행 MLflow 기록 규격](../../requirements/mlflow-tracking-spec.md)

## 학습 결과 폴더 이름

Ultralytics YOLO의 `runs/<task>/<실행명>/` 규칙을 적용한다.
프로젝트의 기본 경로는 `outputs/runs/<task>/`다.
현재 지원하는 `task`는 객체 탐지(`detect`)다.
기본 실행명은 `train`이다.
[Ultralytics YOLO 학습 결과 경로](https://docs.ultralytics.com/modes/train/#where-training-results-are-saved)

```text
outputs/runs/detect/
├── train/              # 첫 학습
│   ├── run.json            # 실행 ID, 시도 상태, MLflow 연결
│   ├── train.log           # 학습 로그. 통합 시 실행 로그도 포함
│   ├── execution.log       # 로그를 분리할 때만 생성
│   ├── config.yaml         # 최초 학습의 설정
│   ├── overrides.yaml      # 최초 학습의 CLI 변경 내역
│   ├── train_config.yaml   # LibreYOLO 학습 설정
│   ├── metrics.jsonl       # 에폭별 지표
│   ├── status.json         # LibreYOLO 학습 상태
│   ├── resumes/            # 재개 시 생성
│   │   └── 001/
│   │       ├── config.yaml     # 재개 호출에서 조합한 Hydra 설정
│   │       ├── overrides.yaml  # 재개 호출의 CLI 변경 내역
│   │       └── train_config.yaml  # 재개 시 학습기에 적용된 설정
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

폴더 이름에는 모델과 데이터셋이 없다.
모델과 데이터셋은 폴더 안의 기록에서 확인한다.

| 파일 | 확인할 값 |
|---|---|
| `config.yaml` | `model.id`, `data` |
| `train_config.yaml` | `data`(데이터셋 YAML 경로), `size` |
| `status.json` | `model_family`, `model_size` |
| `run.json`, MLflow 태그 | `model`, `dataset` |

`status.json`과 `train_config.yaml`의 값은 현행 실행 폴더에서 확인했다(2026-12-05).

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
| `task`, `run_dir` | 작업 종류와 프로젝트 기준 상대 경로다. |
| `mlflow_run_id` | 최초 학습의 MLflow Run ID다. MLflow Run을 열기 전에는 `null`로 둔다. |
| `execution` | 최초 시도의 시작·종료 시각, 상태, 실패 단계를 기록한다. |
| `resumes` | 재개 번호, 체크포인트 경로와 SHA-256, MLflow Run ID를 기록한다. 시도별 `execution`과 `provenance`도 함께 둔다. |
| `sweep_id`, `hydra_job_num` | 최초 학습의 스윕 ID와 Hydra 작업 번호다. 단일 학습에서는 `null`로 둔다. |
| `provenance` | 최초 학습의 코드, 데이터, 가중치 출처다. |

현행 폴더를 처음 재개할 때 `run.json`이 없으면 실행 ID를 부여한다.
확인할 수 없는 최초 실행 정보는 `null`로 둔다.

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
기존 경로를 허용하지 않는 디렉터리 생성으로 이름을 확보한다.
경로 충돌 시 다음 번호로 다시 시도한다.
최초 설정, CLI 변경 내역, 실행 ID를 폴더에 기록한다.

프로젝트가 확보한 실행 폴더를 LibreYOLO에 전달한다.
해당 경로에 한해 LibreYOLO가 기존 폴더를 사용하도록 허용한다.
재개 시 기존 폴더의 잠금을 먼저 확보한다.
잠금을 확보한 뒤 체크포인트와 실행 기록을 확인한다.
시도 기록부터 종료 처리까지 폴더의 배타적 잠금을 유지한다.
정상 종료와 예외 처리 뒤 잠금을 해제한다.
`run.json` 갱신은 같은 폴더의 임시 파일에 쓴다.
기록을 마치면 임시 파일로 `run.json`을 원자적으로 교체한다.
[LibreYOLO 출력 경로와 재개](https://www.libreyolo.com/docs/train/hyperparameters#output-checkpoints-and-stopping)

### 로그 보존과 기록 범위

데이터 검사 전에 실행 로그를 연다.
학습기 초기화 뒤에도 사전 검사 기록을 보존한다.
LibreYOLO 1.8.0은 신규 학습 시 기존 `train.log`를 삭제할 수 있다.
`TrainingStatusCallback`은 시작 에폭이 1 이하일 때 파일을 초기화한다.
[LibreYOLO 1.8.0 로그 처리 소스](https://github.com/LibreYOLO/libreyolo/blob/v1.8.0/libreyolo/training/artifacts.py)

단일 `train.log`는 공개 연동 지점에서 기본 파일 기록을
제어할 수 있고 로그 보존을 검증한 경우에 사용한다.
이 경우 프로젝트가 사전 검사부터 종료까지 기록한다.
공개 학습 호출에서 기본 콜백의 `write_log`를 제어할 수 있는지 확인한다.

조건을 충족하지 못하면 같은 실행 폴더에서 로그를 분리한다.
내부 콜백 교체나 런타임 패치가 필요한 경우에도 분리한다.
프로젝트는 `execution.log`에 검사, 초기화, 예외, 종료를 기록한다.
LibreYOLO는 `train.log`에 학습 진행을 기록한다.
학습 진입 전에 실패하면 `execution.log`만 남을 수 있다.

핸들러 중복 등록과 전파로 인한 중복 기록을 막는다.
메인 프로세스가 받은 워커 오류와 예외의 스택 추적을 기록한다.
정상 종료와 예외 처리 시 프로젝트의 파일 핸들러를 닫고 제거한다.
다음 `-m` 작업은 새 실행 폴더의 로그 파일을 연다.
재개 번호와 진행 메시지는 기존 실행 로그 끝에 이어 쓴다.

데이터 검사에 실패하면 확보한 실행 폴더를 보존한다.
오류와 설정은 해당 폴더에서 확인한다.
Hydra 설정 조합 실패는 콘솔에서 확인한다.

### 재개 설정 이력

신규 학습은 설정에 지정한 초기 가중치를 사용한다.
재개는 실행 폴더의 `weights/last.pt`를 명시적으로 지정한다.
체크포인트를 읽을 수 없거나 재개할 상태가 없으면 실패로 기록한다.
`run.json`에 사용한 체크포인트를 기록한다.

재개는 체크포인트와 기존 실행에 기록된 유효 설정을 기준으로 한다.
학습기에 전달하는 값은 저장된 설정을 기준으로 정한다.
현재 호출에서 Hydra가 채운 기본값으로 기존 설정을 덮어쓰지 않는다.
명시적으로 요청한 변경 중 허용된 항목만 반영한다.
예를 들어 최초 배치 크기가 8이면 이를 생략한 재개에서도 8을 유지한다.
재개에 필요한 기존 설정을 확인할 수 없으면 실패로 기록한다.

| 변경 항목 | 첫 구현의 처리 |
|---|---|
| 모델 구조, 클래스 매핑, 데이터셋, 분할 | 재개를 거부한다. 새 실행에서 변경한다. |
| 배치 크기, 학습률, 옵티마이저, 증강 정책 | 재개를 거부한다. 새 실행에서 변경한다. |
| 목표 에폭 | 기존 값을 유지한다. 변경 지원은 후속 검토로 둔다. |
| 로그 수준, MLflow 사용 여부 | 명시적 변경을 허용한다. 학습 설정과 분리해 적용한다. |
| 허용 규칙이 없는 변경 | 변경 항목을 기록하고 재개를 거부한다. |

최초 `config.yaml`과 `overrides.yaml`을 보존한다.
재개 기록은 `resumes/001/`부터 번호순으로 쓴다.

| 파일 | 재개 시 기록할 값 |
|---|---|
| `config.yaml` | 해당 호출에서 Hydra로 조합한 설정 |
| `overrides.yaml` | 해당 호출의 CLI 변경 내역 |
| `train_config.yaml` | 학습기 초기화가 끝난 뒤 실제 적용된 설정 |

실제 설정의 출처로 `TrainStartEvent.config`를 먼저 검토한다.
이 값에 복원된 설정이 반영되는지 지원 모델별로 확인한다.
LibreYOLO가 재개 시 폴더의 `train_config.yaml`을 갱신하는지 확인한다.
갱신한다면 첫 재개 전에 `train_config.initial.yaml`로 최초 설정을 보존한다.
[LibreYOLO 재개 규칙](https://www.libreyolo.com/docs/train/hyperparameters#resume) · [학습 시작 이벤트](https://www.libreyolo.com/docs/train/loggers#writing-a-callback)

## Hydra 기능 적용 범위

| 기능 | 초안의 동작 |
|---|---|
| 설정 조합 | `defaults`로 모델·추적 도구·실험 설정을 조합한다. `${...}` 변수 참조를 유지한다. [학습 설정](../../../../configs/train/train.yaml) |
| CLI 오버라이드 | 값 수정, `+` 추가, `~` 삭제를 지원한다. 탭 자동 완성은 명령을 입력하는 셸에 설정한다. [오버라이드 문법](https://hydra.cc/docs/1.3/advanced/override_grammar/basic/) · [탭 자동 완성](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/tab_completion/) |
| 다중 실행과 탐색 | `-m`으로 여러 설정 조합을 실행한다. 기본 런처는 로컬에서 순차 실행한다. Optuna를 쓰려면 플러그인을 설치하고 학습 함수에서 최적화 지표를 반환한다. [다중 실행](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/multi-run/) · [Optuna Sweeper](https://hydra.cc/docs/1.3/plugins/optuna_sweeper/) |
| 출력 폴더와 작업 경로 | 프로젝트가 실행별 폴더를 확보한다. `hydra.job.chdir: false`를 유지한다. `data/raw/`는 기존 작업 경로를 기준으로 읽는다. [공통 설정](../../../../configs/common.yaml) · [Hydra 작업 경로](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/working_directory/) |
| 설정 스냅샷 | `.hydra/` 자동 저장을 끈다. 프로젝트가 `config.yaml`과 `overrides.yaml`을 쓴다. Hydra 내부 설정을 담는 `hydra.yaml`은 생략한다. [Hydra 스냅샷](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/working_directory/) |
| 자동 로깅 | Hydra의 `job_logging`과 `hydra_logging`을 끈다. 실행 폴더의 [로그 보존과 기록 범위](#로그-보존과-기록-범위)를 따른다. [Hydra 로깅 설정](https://hydra.cc/docs/1.3/configure_hydra/logging/) |
| 설정 기반 객체 생성 | 출력 설정과 독립된 기능이다. 현재 로거는 `make_loggers()`로 생성한다. `_target_`을 쓰려면 `instantiate()`를 연결한다. [학습 코드](../../../../scripts/train.py) · [Hydra 객체 생성](https://hydra.cc/docs/1.3/advanced/instantiate_objects/overview/) |
| 런처 플러그인 | Joblib이나 Slurm을 연동할 수 있다. 병렬 실행에서 GPU 배정과 폴더 충돌을 검증한다. 원격 실행에서 학습 입력·출력과 MLflow 서버 접근을 확인한다. [Hydra 런처](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/multi-run/#launcher) · [Submitit](https://hydra.cc/docs/1.3/plugins/submitit_launcher/) |

### CLI 변경 이력

데이터 검사 전에 두 파일을 저장한다.

- `config.yaml`에 변수 참조를 해석한 최종 실행 설정을 쓴다.
- `overrides.yaml`에 Hydra의 `overrides.task` 목록을 쓴다.
  `train.batch=32`처럼 사용자가 요청한 CLI 변경 문법을 보존한다.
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

각 학습 폴더에 해당 작업의 로그를 보존한다.
각 학습의 `overrides.yaml`에는 해당 학습에 적용한 값을 쓴다.
각 학습의 `run.json`과 MLflow 태그에 스윕 ID와 작업 번호를 쓴다.
스윕 폴더에서 하위 실행 목록이 필요할 때 `sweep.json`을 검토한다.

## MLflow 연결

최종 실행명을 MLflow run 이름으로 쓴다.
프로젝트 `run_id`와 `run_dir`을 MLflow 태그로 기록한다.
MLflow Run을 열면 발급된 ID를 `run.json`에 기록한다.
재개할 때는 같은 `run_id` 태그로 새 MLflow Run을 연결한다.
재개 번호도 태그로 쓴다.
최초 학습과 재개의 지표는 MLflow에서 별도 Run으로 표시된다.
전체 학습의 손실 곡선은 MLflow의 한 Run에서 이어서 볼 수 없다.
각 MLflow Run에 해당 시도의 `config.yaml`을 올린다.
설정 업로드 조건은 기존 MLflow 기록 규격을 따른다.
모델과 데이터셋은 MLflow 태그에서도 확인한다.
학습 중에는 에폭별 지표를 기록한다.
데이터 검사 실패는 로컬 실행 로그에서 확인한다.
`tracking=none`이면 로컬 폴더에서 지표와 설정을 확인한다.
[MLflow 기록 규격](../../requirements/mlflow-tracking-spec.md)

재개를 같은 MLflow Run에 기록하면 파라미터 변경이 제한된다.
새 MLflow Run을 쓰면 시도별 설정과 아티팩트를 보존할 수 있다.
[MLflow 파라미터 규칙](https://mlflow.org/docs/latest/api_reference/rest-api.html#log-batch)

### 지표와 아티팩트 범위

MLflow 지표는 해당 시도에서 실행한 에폭만 기록한다.
재개 시 에폭 번호는 체크포인트에서 이어 간다.
아티팩트 업로드 옵션은 현행 규격을 따른다.

| 기록 | 범위 |
|---|---|
| `config.yaml`, `train_config.yaml` | 해당 MLflow Run의 Hydra 설정과 학습기에 적용된 설정. |
| `run-history/metrics.jsonl` | 해당 시도 종료 시점의 로컬 지표 파일. 이전 시도 기록이 포함될 수 있다. |
| `run-history/best.pt` | 실행 폴더의 최고 성능 가중치. 이전 시도에서 생성했을 수 있다. |

`run-history/`는 MLflow 아티팩트의 경로다.
재개 시 `metrics.jsonl`의 추가·덮어쓰기 동작을 확인한다.
체크포인트 이후 에폭 행이 남는 경우도 검증한다.
연속 지표 파일을 제공할 범위는 이 검증 후 확정한다.
[LibreYOLO 지표 기록](https://www.libreyolo.com/docs/train/loggers#what-every-run-writes-anyway)

### MLflow 저장소 전환

현재 서버의 아티팩트 경로는 `outputs/mlflow/artifacts/`다.
신규 서버에서 기본 `mlartifacts/`를 쓸지는 별도로 검토한다.
전환 시 기존 실행의 설정과 가중치를 열어 검증한다.
[MLflow 서버 문서](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/)

## 데이터와 가중치 출처

전체 Git 커밋 SHA, 브랜치, 작업 트리 수정 여부를 기록한다.
데이터셋 이름, 분할 파일 해시, LibreYOLO 버전을 기록한다.
DVC로 추적하는 데이터와 초기 가중치의 포인터 해시를 기록한다.
포인터가 가리키는 해시와 실제 사용한 가중치의 SHA-256을 구분한다.
가중치를 자동으로 받았으면 내려받은 파일의 SHA-256을 기록한다.
DVC 포인터가 없으면 해당 값을 `null`로 둔다.
재개 시 코드와 데이터 출처를 다시 수집한다.
사용한 가중치는 해당 시도의 체크포인트로 식별한다.
비교할 출처 값은 MLflow 태그에도 기록한다.
원본 데이터 식별 방식은 별도 검토한다.
[DVC 포인터 규격](https://doc.dvc.org/user-guide/project-structure/dvc-files#output-entries)

현재 가공 데이터와 초기 가중치의 포인터는 Git에 등록되어 있다.
커밋된 `.dvc/config`에는 원격 저장소 설정이 없다.
[가공 데이터 포인터](../../../../data/processed/aihub101-ped-v2.dvc) · [초기 가중치 포인터](../../../../weights/LibreYOLOXs.pt.dvc) · [DVC 설정](../../../../.dvc/config)

학습 전 `dvc status`로 DVC 추적 입력의 일치 여부를 확인한다.
불일치와 확인 불가는 실행 기록에 구분해 남긴다.
불일치 시 신규 학습을 제한할지는 별도 검토한다.
재개에 필요한 기존 데이터 출처를 확인할 수 없는 경우도 검토한다.
원격 저장소의 복원 가능 여부는 빈 작업 공간의 `dvc pull`로 검증한다.
[DVC 작업 공간 상태](https://doc.dvc.org/command-reference/status) · [DVC 원격 복원](https://doc.dvc.org/command-reference/pull)

작업 트리가 변경된 경우 Git 커밋만으로 같은 코드를 복원할 수 없다.
재현이 필요한 실행은 커밋된 코드로 실행하거나 변경 내역을 보관한다.

## 구현 순서

1. 실행 폴더 확보, 잠금, 시도 상태 기록을 검증한다.
2. 설정 저장, 초기화 전후 로그 보존, MLflow 시도 연결을 검증한다.
3. 재개 체크포인트, 기존 설정 유지, 지표 범위를 검증한다.
4. DVC 입력 확인과 스윕의 실행별 기록을 검증한다.
5. 검증 후 승인된 항목을 MLflow 규격에 반영한다.

`scripts/train.py`는 실행 순서를 조립한다.
학습 호출, MLflow 연결, 출처 수집은 기존 모듈에서 담당한다.
폴더와 잠금, 파일 핸들러의 모듈 분리는 구현 범위에 맞춰 결정한다.

## 검증 기준

| 실행 조건 | 확인할 결과 |
|---|---|
| 신규 학습의 데이터 검사 실패 | 로그와 설정을 남긴다. `run.json`에서 실패 단계와 종료 시각을 확인한다. `mlflow_run_id`는 `null`이다. |
| 초기화 실패 또는 처리 가능한 중단 | 시도의 상태와 종료 시각을 기록한다. 같은 폴더의 잠금을 해제한다. |
| 짧은 학습 성공 | 학습기 초기화 이후에도 사전 검사 메시지가 남는다. 통합 시 두 종류의 메시지는 `train.log`에 한 번씩 남는다. 분리 시 각각 `execution.log`와 `train.log`에 남는다. |
| MLflow를 켠 학습 | MLflow 이름은 폴더 이름과 같다. `run_id`와 `run_dir` 태그가 `run.json`과 일치한다. 설정 업로드를 켰으면 두 곳의 설정값이 같다. |
| 새 학습 3회 | `detect/train/`, `detect/train-2/`, `detect/train-3/`에 각각 저장한다. |
| `name=baseline`으로 학습 2회 | `detect/baseline/`과 `detect/baseline-2/`에 저장한다. MLflow 표시 이름도 폴더 이름과 일치한다. |
| `resume=true name=train-2` | `last.pt`를 사용한다. 최초 설정과 `run_id`를 보존한다. 재개 설정과 출처를 남긴다. 실행 로그에 이어 쓴다. MLflow를 켰으면 새 MLflow Run ID를 기록한다. |
| `train.batch=8`로 시작한 실행을 배치 지정 없이 재개 | Hydra 기본값이 달라도 실제 배치는 8이다. 재개의 `train_config.yaml`에서 8을 확인한다. |
| 첫 구현에서 목표 에폭 변경 요청 | 기존 학습 설정을 보존하고 재개를 거부한다. |
| 재개할 체크포인트가 없거나 손상됨 | 실패를 기록한다. 신규 학습을 시작하지 않는다. |
| 모델 구조 또는 데이터셋을 바꿔 재개 요청 | 재개를 거부한다. 기존 체크포인트와 설정을 보존한다. |
| 학습 중단 뒤 재개 | `last.pt`의 에폭 다음부터 시작한다. MLflow 지표와 전체 실행 아티팩트의 범위를 구분한다. 체크포인트 이후 로컬 지표 행의 처리도 확인한다. |
| 같은 실행을 동시에 재개 | 한 작업만 체크포인트와 실행 폴더에 쓴다. |
| 신규 학습에 `tracking=none` | 로컬 설정과 학습 지표를 기록한다. `run.json`의 MLflow Run ID는 `null`이다. |
| 같은 이름으로 학습 2개 동시 시작 | 실행마다 다른 폴더에 저장한다. |
| 같은 폴더 이름으로 새 학습 | 새 `run_id`가 이전 실행의 ID와 다르다. |
| 모델이 다른 두 학습 | 폴더 이름은 `train/`, `train-2/`다. `config.yaml`과 MLflow 태그에서 모델을 구분한다. |
| `-m train.batch=16,32` | 스윕 폴더에 `multirun.yaml`이 있다. 로그는 실행별 폴더에 남고 이전 실행의 핸들러는 제거된다. 두 실행의 스윕 ID는 같고 작업 번호는 다르다. 각 `overrides.yaml`의 배치 값이 해당 `config.yaml`과 같다. |
| DVC로 추적한 초기 가중치 사용 | DVC 포인터 해시와 실제 사용한 파일의 SHA-256을 각각 확인한다. |
| DVC 입력 불일치 또는 상태 확인 불가 | 실행 기록에서 두 경우를 구분한다. |
| 이전 Git 커밋의 DVC 입력 복원 | 캐시가 없는 작업 공간에서 해당 버전의 데이터와 가중치를 가져와 확인한다. |
