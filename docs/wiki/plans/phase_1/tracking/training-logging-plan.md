---
type: plan
version: "0.0.0-draft.21"
status: 완료
tags: [training, logging, implementation-plan, hydra, mlflow]
phase: [1]
sources: ["wiki/specs/training/training-logging-design.md", "wiki/specs/training/training-architecture.md", "wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/specs/adr/adr-0003-training-run-naming.md", "wiki/specs/adr/adr-0004-short-run-dataset-names.md", "wiki/plans/phase_1/tracking/training-naming-plan.md", "wiki/GLOSSARY.md"]
created: 2026-12-05
updated: 2026-12-21
---

# 학습 실행 기록 1차 구현 계획 (초안)

설계 `0.1.0-draft.12`를 기준으로 [W1~W10](#9-진행-현황)을 마쳤다.
[스모크 검증](#54-실행-결과-2026-12-05) 뒤 1차 규격 `0.1.0`을 발행했다.

> [!note] 실행명과 경로는 1차 검증 당시 값이다.
> 기존 실행을 찾으려면 [실행 기록 확인](training-naming-plan.md#실제-실행-기록-확인)을 따른다.
> 새 학습을 시작하거나 중단한 학습을 재개할 때는 [현재 학습 명령](../../../../../README.md#학습)을 쓴다.
> [실행과 시도](../../../GLOSSARY.md#학습과-실험-기록)의 기록 방식은 [학습 실행 기록 설계](../../../specs/training/training-logging-design.md)를 따른다.

> [!note] 갱신됨 (2026-12-06)
> 실행 폴더와 데이터셋 이름 규칙이 [ADR-0004](../../../specs/adr/adr-0004-short-run-dataset-names.md)로 바뀌었다.
> 이 문서의 예시(`yolox-s_aihub101-ped-v2`, `-v2`)는 1차 규칙이다. 1차 기록이라 고치지 않는다.
> 2차 작업은 [설계의 2차 구현 범위](../../../specs/training/training-logging-design.md#2차-구현-범위)에 있다.

## 1. 범위

| 구분 | 내용 |
|---|---|
| 포함 | 설계의 [구현 순서](../../../specs/training/training-logging-design.md#구현-순서) 1~4단계. [1차 검증 기준](../../../specs/training/training-logging-design.md#1차-검증-기준) 전체. |
| 제외 | 설계의 [후속 범위](../../../specs/training/training-logging-design.md#후속-범위). 전처리 실행 기록. |
| 마무리 | 검증 후 설계를 승인받아 `0.1.0`으로 발행한다. 관련 문서를 고친다(W10). |

## 2. 작업 규칙

- 모든 명령은 `lab` 컨테이너에서 실행한다.
  예: `docker compose run --rm lab pytest tests/src/training`
- `src/training/` 모듈끼리는 서로 import하지 않는다.
  `scripts/training/train.py`가 반환값을 다음 함수로 넘긴다.
  [학습 구조 6절](../../../specs/training/training-architecture.md#6-모듈-간-의존성)
- Hydra와 OmegaConf는 `scripts/`에서만 쓴다.
  [ADR-0002](../../../specs/adr/adr-0002-scripts-by-output-stage.md)
- LibreYOLO 패키지 코드는 고치지 않는다.
- 작업 단위마다 단위 테스트를 함께 쓴다.
  `scripts/` 함수의 테스트는 `tests/scripts/`에 둔다.
- 작업 단위마다 커밋한다. 커밋 전에 메시지와 대상 파일을 사용자에게 보여 준다.
  메시지 예: `feat(training): 실행 폴더 확보와 잠금 추가`

## 3. 출발점

2026-12-05 기준이다.

| 파일 | 현재 동작 | 바뀌는 점 | 작업 |
|---|---|---|---|
| `configs/train/train.yaml` | `project: outputs/runs`, `resume: false` | `task`, `project: outputs/runs/${task}`, `resume: null`, 스윕 경로 | W1, W8 |
| `scripts/training/train.py` | 검사, 출처, 로거, 학습을 차례로 호출한다. 실패하면 `sys.exit(1)` | 신규 학습과 재개 흐름을 조립한다. 예외를 Hydra에 넘긴다 | W5, W7, W8 |
| `scripts/_common.py` | 콘솔 로그 설정, 설정 값 풀기 | 변경 없음 | — |
| `src/training/runner.py` | `free_run_name`이 `exists()`로 이름을 찾는다. `exist_ok=resume` | 이름 확보는 `rundir`로 옮긴다. `exist_ok=True` 고정. 학습 시작 알림 | W2, W3 |
| `src/training/tracking.py` | 시작 시 태그와 `config.yaml`, 종료 시 `metrics.jsonl`을 올린다 | 서버 확인, Run 조회, 재개 모드, Run ID 알림 | W5, W7 |
| `src/training/provenance.py` | 짧은 커밋, 브랜치, 수정 여부, 데이터셋, 분할 해시 | 전체 SHA, LibreYOLO 버전, 가중치 SHA-256 | W6 |
| `src/training/checks.py` | 데이터셋 YAML, COCO JSON, 원본 링크 검사 | 변경 없음 | — |
| `src/training/rundir.py` | 없음 | 폴더 확보, 잠금, `run.json` 원자적 쓰기 | W2, W3 |
| `src/training/runlog.py` | 없음 | `execution.log` 핸들러 | W4 |
| `src/training/resume.py` | 없음 | 재개 전 검사, 설정 비교 | W7 |

## 4. 작업 단위

| ID | 작업 | 설계 단계 | 선행 작업 |
|---|---|---|---|
| W1 | 학습 설정 변경 | 1 | — |
| W2 | 실행 폴더 확보와 잠금 | 1 | W1 |
| W3 | `run.json` 기록과 시도 상태 | 1 | W2 |
| W4 | `execution.log` 분리 | 2 | W2 |
| W5 | 신규 학습 흐름: 설정 저장, 서버 확인, MLflow 연결 | 2 | W3, W4, W6 |
| W6 | 출처 확장 | 2 | — |
| W7 | 재개 | 3 | W5 |
| W8 | 스윕 기록과 종료 코드 | 4 | W5 |
| W9 | 스모크 검증 | — | W1~W8 |
| W10 | 문서 반영 | 5 | W9 |

W6은 다른 작업과 따로 진행할 수 있다.

### W1. 학습 설정 변경

바꿀 파일: `configs/train/train.yaml`, `tests/scripts/training/test_train_config.py`

- [x] `task: detect`를 추가한다.
- [x] `project`를 `outputs/runs/${task}`로 바꾼다.
- [x] `resume`의 기본값을 `null`로 바꾼다.
- [x] 이름 주석의 `-v2, -v3` 설명을 유지한다.

완료 조건:

- `python scripts/training/train.py --cfg job --resolve`에서 `project: outputs/runs/detect`가 보인다.
- `resume: null`이 보인다.

### W2. 실행 폴더 확보와 잠금

바꿀 파일: `src/training/rundir.py`, `tests/src/training/test_rundir.py`
설계: [실행 폴더 확보](../../../specs/training/training-logging-design.md#실행-폴더-확보)

- [x] `claim(root, name) -> Path`를 만든다.
  `os.mkdir`로 폴더를 만든다. `FileExistsError`가 나면 다음 번호로 다시 시도한다.
  번호 규칙은 현재 `free_run_name`과 같다(`-v2`부터).
  기본 실행명 끝의 데이터셋 버전을 그대로 보존한다.
- [x] `lock(run_dir)` 컨텍스트 관리자를 만든다.
  폴더를 `os.open(..., O_RDONLY)`로 열고 `fcntl.flock(LOCK_EX | LOCK_NB)`를 건다.
  잠금이 있으면 `RunDirBusy`를 낸다.
  폴더 자체에 잠그므로 잠금 파일을 따로 만들지 않는다.

W5에서 신규 진입점을 연결할 때 `runner.free_run_name`을 제거한다.
프로젝트가 확보한 폴더에만 `exist_ok=True`를 전달한다.

단위 테스트:

- 같은 이름으로 세 번 부르면 `name`, `name-v2`, `name-v3`이 생긴다.
- `name-v2`를 넣으면 `name-v3`이 생긴다.
- 잠금을 건 폴더에 다시 잠그면 `RunDirBusy`가 난다.
  `flock`은 열린 파일 단위로 잠그므로 같은 프로세스에서도 확인할 수 있다.
- 잠금을 풀면 다시 잠글 수 있다.

### W3. `run.json` 기록과 시도 상태

바꿀 파일: `src/training/rundir.py`, `src/training/runner.py`
설계: [실행 식별](../../../specs/training/training-logging-design.md#실행-식별), [시도 상태](../../../specs/training/training-logging-design.md#시도-상태)

- [x] `write_record(run_dir, record)`를 만든다.
  같은 폴더의 임시 파일에 쓰고 `fsync`한 뒤 `os.replace`로 교체한다.
- [x] `read_record(run_dir) -> dict`를 만든다.
- [x] 시각은 UTC ISO 8601로 쓴다. LibreYOLO `status.json`과 같은 기준이다.
- [x] `runner.train`에 학습 시작 알림 인자를 추가한다.
  LibreYOLO `on_train_start`에서 `start_epoch`를 받아 넘긴다.
  이 callback은 MLflow를 호출하지 않는다.
  실패 단계를 "학습 초기화"와 "학습"으로 나누는 데 쓴다.

`run.json` 예시다. 설계의 [실행 식별](../../../specs/training/training-logging-design.md#실행-식별) 표를 구체화했다.

```json
{
  "schema_version": 1,
  "run_id": "3f6c2a1e-6b1d-4f53-9a51-2a8d6f0c9b17",
  "run_name": "yolox-s_aihub101-ped-v2",
  "task": "detect",
  "run_dir": "outputs/runs/detect/yolox-s_aihub101-ped-v2",
  "mlflow_run_id": "<32자 MLflow Run ID>",
  "sweep_id": null,
  "hydra_job_num": null,
  "execution": {
    "started_at": "2026-12-06T01:00:00Z",
    "ended_at": "2026-12-06T02:00:00Z",
    "status": "completed",
    "failed_stage": null,
    "error": null
  },
  "provenance": {
    "git_commit": "<40자 커밋 SHA>",
    "git_branch": "refactor/hydra-config",
    "git_dirty": false,
    "dataset": "aihub101-ped-v2",
    "split_hash": "<12자>",
    "libreyolo_version": "1.8.0",
    "weights": {"path": "weights/LibreYOLOXs.pt", "sha256": "<64자>"}
  },
  "resumes": []
}
```

| 필드 | 값 |
|---|---|
| `execution.status` | `running`, `completed`, `failed`, `interrupted` |
| `execution.failed_stage` | `setup`, `data_check`, `trainer_init`, `training`, `finalize`, `null` |
| `execution.error` | 예외 종류와 메시지 한 줄. 스택 추적은 `execution.log`에 쓴다. |
| `resumes[]` | `number`, `checkpoint.path`, `checkpoint.sha256`, `start_epoch`, `execution`, `provenance` |

`interrupted`는 `KeyboardInterrupt`로 끝난 경우다.
SIGTERM도 `KeyboardInterrupt`로 바꿔 받는다. `docker stop`도 `interrupted`로 기록된다(2026-12-11).
이때 `error`는 `KeyboardInterrupt: SIGTERM`이다.
SIGKILL 같은 강제 종료로 `running`이 남으면 잠금이 풀린 것으로 비정상 종료를 판단한다.

`setup`은 데이터 검사 전 단계다. 실행 기록, 로그 파일, `config.yaml`을 쓸 때의 오류다(2026-12-11 추가).

단위 테스트:

- 쓰기 도중 예외가 나도 기존 `run.json`이 남는다.
- 쓴 값과 읽은 값이 같다.

### W4. `execution.log` 분리

바꿀 파일: `src/training/runlog.py`(신규)
설계: [로그 보존과 기록 범위](../../../specs/training/training-logging-design.md#로그-보존과-기록-범위)

- [x] `attach(path) -> Handler`와 `detach(handler)`를 만든다.
  루트 로거에 `FileHandler`를 붙인다. 모드는 덧붙이기(`"a"`)다.
- [x] `libreyolo` 로거와 하위 로거의 기록은 필터로 뺀다.
  LibreYOLO 기록은 LibreYOLO가 `train.log`에 쓴다.
- [x] 형식은 콘솔 로그와 같게 한다. 날짜를 포함한다.
- [x] `detach`는 핸들러를 닫고 루트 로거에서 뗀다.

단위 테스트:

- `libreyolo.*` 기록은 파일에 없고 프로젝트 기록은 있다.
- `detach` 뒤에는 루트 로거에 핸들러가 남지 않는다.
- 두 번 붙였다 떼도 기록이 중복되지 않는다.
- 다시 붙이면 기존 내용 뒤에 이어 쓴다.

### W5. 신규 학습 흐름

바꿀 파일: `scripts/training/train.py`, `src/training/runner.py`, `src/training/tracking.py`
설계: [CLI 변경 이력](../../../specs/training/training-logging-design.md#cli-변경-이력), [신규 학습의 서버 확인](../../../specs/training/training-logging-design.md#신규-학습의-서버-확인), [MLflow 연결](../../../specs/training/training-logging-design.md#mlflow-연결)

`scripts/training/train.py`의 신규 학습 순서다.

1. 설정을 풀고 콘솔 로그를 연다.
2. `tracking=mlflow`이면 `tracking.check_server(uri, timeout=5)`를 부른다.
   실패하면 서버 시작 명령과 `tracking=none`을 안내하고 예외를 낸다.
3. `rundir.claim`으로 폴더를 확보하고 `rundir.lock`을 건다.
4. `run.json`을 처음 쓴다. 상태는 `running`이다.
5. `runlog.attach`로 `execution.log`를 연다.
6. `config.yaml`과 `overrides.yaml`을 쓴다.
   `overrides.yaml`은 `HydraConfig.get().overrides.task`다.
7. 데이터를 검사하고 출처를 모은다. `run.json`의 `provenance`를 채운다.
8. 로거를 만든다. 태그에 `run_id`, `run_dir`을 더한다.
9. 학습을 부른다. MLflow Run ID를 받으면 바로 `run.json`에 쓴다.
   초기화가 끝나면 `train_config.yaml`을 MLflow에 올린다.
   학습이 중단돼도 최초 유효 설정을 보존한다.
10. 종료 처리에서 다음을 한다.
    - `train_config.yaml`을 `train_config.initial.yaml`로 복사한다.
    - `run.json`에 종료 시각과 상태를 쓴다.
    - 로그 핸들러를 떼고 잠금을 푼다.

작업 목록:

- [x] 학습 인자를 만드는 부분을 `build_train_call(config: dict)`로 분리한다.
  입력은 변수 참조를 푼 설정 dict다. 출력은 가중치, 데이터셋 YAML, 학습 인자다.
  재개(W7)도 같은 함수를 쓴다.
- [x] `sys.exit(1)`을 지우고 예외를 다시 낸다. Hydra가 종료 코드 `1`을 준다.
- [x] `tracking.check_server`를 만든다. `urllib`로 `<uri>/health`를 부른다. 재시도는 없다.
- [x] `TaggedMLflowLogger`에 Run ID 알림 인자를 추가한다.
  `start_run` 직후 `mlflow.active_run().info.run_id`를 넘긴다.

단위 테스트:

- `build_train_call`이 `train` 값, `seed`, 데이터셋 YAML 경로를 그대로 만든다.
- `check_server`가 응답 없음과 200 외 응답에서 예외를 낸다(가짜 서버 사용).
- Run ID 알림이 `start_run` 뒤 한 번 불린다.

### W6. 출처 확장

바꿀 파일: `src/training/provenance.py`, `tests/src/training/test_provenance.py`
설계: [데이터와 가중치 출처](../../../specs/training/training-logging-design.md#데이터와-가중치-출처)

- [x] `git_commit`을 `rev-parse HEAD`의 전체 SHA로 바꾼다. MLflow 태그도 같은 값을 쓴다.
- [x] `libreyolo_version()`을 만든다. `importlib.metadata.version("libreyolo")`를 쓴다.
- [x] `file_sha256(path) -> str | None`을 만든다. 전체 64자를 쓴다. 파일을 나눠 읽는다.
- [x] 기존 `split_hash`(12자)는 바꾸지 않는다.

단위 테스트:

- 커밋 값이 40자다.
- 없는 파일의 해시는 `None`이다.
- 알려진 내용의 SHA-256이 맞다.

### W7. 재개

바꿀 파일: `src/training/resume.py`(신규), `src/training/tracking.py`, `scripts/training/train.py`
설계: [재개 설정 이력](../../../specs/training/training-logging-design.md#재개-설정-이력), [재개를 거부한 뒤](../../../specs/training/training-logging-design.md#재개를-거부한-뒤), [재개 시 로거 동작](../../../specs/training/training-logging-design.md#재개-시-로거-동작)

`scripts/training/train.py`의 재개 순서다.

1. `resume` 경로를 저장소 루트 기준 상대 경로로 바꾼다.
2. 재개 전 검사 1~6을 한다. 하나라도 걸리면 거부 사유와 두 대안을 출력하고 예외를 낸다.
   검사 4(잠금)는 확보한 채로 다음 단계로 간다.
3. `train_config.initial.yaml`이 없으면 지금의 `train_config.yaml`을 복사한다.
4. 폴더의 `config.yaml`을 읽어 `build_train_call`로 인자를 만든다.
5. 인자에 `project`(폴더의 상위 경로), `name`(폴더 이름), `exist_ok=True`를 넣는다.
   `resume`에는 `weights/last.pt` 경로를 넣는다.
6. `resumes`에 시도를 추가한다. 체크포인트 경로와 SHA-256을 쓴다.
7. `execution.log`를 이어 쓰기로 연다.
8. 로거를 재개 모드로 만든다. 추적 설정은 폴더의 `config.yaml` 값을 쓴다.
9. 학습을 부른다. 시작 알림의 `start_epoch`를 `resumes`에 쓴다.
10. 종료 처리에서 `train_config.yaml`과 `train_config.initial.yaml`을 비교한다.
    `project`, `name`, `exist_ok`, `resume`은 비교하지 않는다. 다르면 경고를 남긴다.

작업 목록:

- [x] `resume.check_overrides(task_overrides)`: `resume=` 외의 항목이 있으면 거부한다.
- [x] `resume.check_files(run_dir)`: `run.json`, `config.yaml`, `weights/last.pt`를 확인한다.
- [x] `resume.check_location(record, rel_path)`: `run_dir`과 비교한다.
- [x] `resume.check_version(record, current)`: LibreYOLO 버전을 비교한다.
- [x] `resume.diff_config(initial, current, ignore)`: 다른 키와 값을 돌려준다.
- [x] `tracking.check_run(uri, run_id)`: 서버 확인 뒤 `MlflowClient.get_run`을 부른다.
  `MLFLOW_HTTP_REQUEST_MAX_RETRIES=0`, `MLFLOW_HTTP_REQUEST_TIMEOUT=5`로 부른다.
- [x] `TaggedMLflowLogger`에 `resume_run_id`를 추가한다.
  - 시작: 상위 클래스를 부르지 않는다. `start_run(run_id=...)`만 한다.
    파라미터, 태그, `config.yaml`은 기록하지 않는다.
  - 종료: `metrics.jsonl`과 `best.pt`만 올리고 Run을 닫는다.
- [x] 거부 메시지에 두 대안의 명령을 넣는다.
- [x] 이전 체크포인트로 새 학습을 시작하면 출처의 `run_id`를 기록한다.

단위 테스트:

- 검사 함수마다 통과 사례와 거부 사례를 둔다.
- `name=baseline`으로 만든 `baseline-v2/`를 재개하면 `name`이 `baseline-v2`다.
- 최초 `train.batch=8`인 `config.yaml`로 만든 인자의 `batch`가 8이다.
- 재개 모드 로거는 `log_params`, `set_tags`, `log_dict`를 부르지 않는다(가짜 `mlflow` 사용).
- 재개 모드 로거는 종료 시 `train_config.yaml`을 올리지 않는다.

### W8. 스윕 기록과 종료 코드

바꿀 파일: `configs/train/train.yaml`, `scripts/training/train.py`
설계: [스윕 출력과 실패 처리](../../../specs/training/training-logging-design.md#스윕-출력과-실패-처리)

- [x] `hydra.sweep.dir`을 `outputs/sweeps/${now:%Y-%m-%d_%H-%M-%S-%f}`로 둔다.
- [x] `hydra.sweep.subdir`을 빈 문자열로 둔다.
- [x] 다중 실행이면 `sweep_id`에 스윕 폴더 이름을 쓴다.
  `hydra_job_num`에 `HydraConfig.get().job.num`을 쓴다.
- [x] 단일 실행이면 두 값은 `null`이다.
- [x] 작업 실패 시 W5의 종료 처리를 모두 한 뒤 예외를 다시 낸다.

확인할 동작:

- Hydra 1.3.8의 `run_job`은 작업 예외를 결과에 담는다.
  기본 Sweeper는 한 묶음을 모두 실행한 뒤 결과를 읽어 예외를 낸다.
  `max_batch_size: null`이면 모든 작업이 한 묶음이다.
  [기본 Sweeper 소스](https://github.com/hydra-ecosystem/hydra/blob/v1.3.8/hydra/_internal/core_plugins/basic_sweeper.py#L154-L170)
- `sys.exit`가 내는 `SystemExit`는 이 방식으로 잡히지 않는다. W5에서 지운다.
- 스윕 폴더 이름이 작업마다 같은지 스모크 검증에서 확인한다.

## 5. 스모크 검증 (W9)

설계의 1차 검증 기준을 어떤 방법으로 확인할지 정한다.
단위는 `pytest`다. 스모크는 mini 데이터셋으로 실제 학습을 돌린다.
mini 1에폭은 약 107초 걸린다(2026-11-29, `yolox-s_aihub101-ped-mini`).

### 5.1 준비

```bash
docker compose up -d mlflow
docker compose run --rm lab pytest
```

스모크 결과 폴더는 검증 후 지운다.
MLflow의 스모크 Run은 `purpose=smoke` 태그로 구분한다.

### 5.2 검증 기준별 방법

| 설계 검증 기준 | 방법 | 명령 또는 절차 | 작업 |
|---|---|---|---|
| 같은 조건으로 신규 학습 3회 | 단위 + 스모크 | `experiment=smoke tracking=none`을 3회 실행한다. | W2 |
| 데이터 검사 실패 | 스모크 | `experiment=smoke tracking=none data_config_dir=configs/missing-data` | W3 |
| 짧은 학습 성공 | 스모크 | `experiment=smoke` | W4, W5 |
| 학습 초기화 실패 | 스모크 | `experiment=smoke tracking=none +train.cache=disk` | W3 |
| MLflow를 켠 학습 | 스모크 | `experiment=smoke`. MLflow 화면에서 이름과 태그를 본다. | W5 |
| `tracking=none` | 스모크 | `experiment=smoke tracking=none` | W5 |
| 서버가 꺼진 채 `tracking=mlflow` 신규 학습 | 스모크 | `docker compose stop mlflow` 뒤 `experiment=smoke` | W5 |
| 서버가 꺼진 채 `tracking=none` 신규 학습 | 스모크 | 위 상태에서 `experiment=smoke tracking=none` | W5 |
| 배치 크기 8로 시작한 학습 재개 | 스모크 | 5.3절 절차 | W7 |
| 재개 후 설정 비교 | 스모크 | 5.3절 절차에서 경고가 없는지 본다. | W7 |
| `name=baseline`으로 만든 `baseline-v2/` 재개 | 단위 | `build_train_call`과 경로 결정 | W7 |
| 폴더를 이동하거나 이름을 바꾼 뒤 재개 | 단위 | `check_location` | W7 |
| MLflow를 켠 학습 재개 | 스모크 | 5.3절 절차. 같은 Run에 에폭 2~3 지표가 이어지는지 본다. | W7 |
| 저장된 MLflow Run 조회 실패 | 스모크 | 5.3절 중단 뒤 `docker compose stop mlflow`, 재개 | W7 |
| 같은 Run에서 에폭 재실행 | 관찰 | 재현이 어렵다. 체크포인트 저장 전에 멈춘 경우에만 생긴다. 발생하면 기록한다. | W7 |
| `resume`과 다른 오버라이드를 함께 지정 | 단위 + 스모크 | `resume=<폴더> train.batch=16` | W7 |
| 최초 학습과 LibreYOLO 버전이 다른 재개 | 단위 | `check_version` | W7 |
| `run.json` 또는 `last.pt`가 없는 폴더 재개 | 단위 + 스모크 | `check_files`와 검증용 빈 폴더의 재개 거부를 확인한다. | W7 |
| LibreYOLO가 읽지 못하는 체크포인트로 재개 | 스모크 | 검증용 폴더에 손상된 `last.pt`를 두고 재개한다. | W7 |
| 이전 가중치로 신규 학습 | 스모크 | `experiment=smoke model.weights=<폴더>/weights/last.pt` | W6 |
| 스윕의 모든 작업 성공 | 스모크 | `-m experiment=smoke tracking=none train.batch=8,16` | W8 |
| 스윕 중 한 작업 실패 | 스모크 | `-m experiment=smoke tracking=none data_config_dir=configs/missing-data,configs/data` | W8 |

명령 앞에는 `docker compose run --rm lab python scripts/training/train.py`를 붙인다.

### 5.3 재개 검증 절차

1. `experiment=smoke train.epochs=3 train.batch=8`로 학습을 시작한다.
2. 다른 터미널에서 `metrics.jsonl`의 줄 수를 본다.
3. 1줄이 생기면 `Ctrl+C`로 멈춘다.
4. `run.json`의 상태가 `interrupted`인지 본다.
5. `resume=<폴더>`로 재개한다.
6. 다음을 확인한다.
   - `resumes[0].start_epoch`가 2다.
   - `train_config.yaml`의 `batch`가 8이다.
   - 설정 비교 경고가 없다.
   - MLflow에서 같은 Run에 에폭 1~3 지표가 있다.
   - Run의 `config.yaml`, `train_config.yaml`이 최초 파일이다.

### 5.4 실행 결과 (2026-12-05)

`lab`에서 전체 pytest 51개가 통과했다.
RTX 5070 Ti에서 YOLOX-s로 1차 스모크를 실행했다.
신규 학습 1회는 전체 mini 데이터셋으로 실행했다.
나머지 스모크는 mini에서 뽑은 샘플로 실행했다.
샘플은 학습 64장, 검증 32장, 테스트 32장이다.
중단·재개 검증에서는 `train.workers=0`을 사용했다.

| 항목 | 확인 결과 |
|---|---|
| 신규 학습과 출력 | 전체 mini 1에폭 완료. MLflow 표시명과 태그가 `run.json`과 일치했다. 설정·지표·최고 가중치 아티팩트를 확인했다. |
| 반복 실행과 로컬 기록 | 기본명, `-v2`, `-v3`에 저장했다. MLflow 서버가 꺼져 있어도 `tracking=none`으로 학습했다. |
| 검사와 초기화 오류 | 데이터 경로 오류는 `data_check`로 기록했다. 학습기 초기화 오류와 손상된 재개 체크포인트는 `trainer_init`으로 기록했다. |
| MLflow 장애 | 신규 학습과 재개가 각각 2.87초에 코드 `1`로 끝났다. 신규 폴더는 생성되지 않았다. 재개 기록과 체크포인트는 그대로였다. |
| 중단과 재개 | 1에폭 뒤 중단했다. 배치 크기 8로 2에폭부터 재개했다. 같은 MLflow Run에 1~3에폭 지표가 있다. 두 설정 아티팩트와 최초 내용이 일치했다. |
| 재개 입력 검사 | 접미사가 붙은 경로 선택과 이동 경로·버전 불일치 거부를 단위 테스트로 확인했다. 기존 폴더와 추가 오버라이드 거부는 실제 CLI에서 확인했다. |
| 이전 가중치로 신규 학습 | 새 프로젝트 Run과 MLflow Run을 만들었다. 1에폭부터 시작했다. 원래 실행 ID와 입력 가중치 해시를 확인했다. |
| 스윕 | 두 작업 성공 시 코드 `0`이다. 첫 작업 실패 시 두 번째 작업이 완료된 뒤 코드 `1`이다. 파일과 스윕 ID가 작업별로 맞았다. |
| 동일 에폭 중복 | 이번 재개에서는 관찰하지 못했다. |

**검증 중 발견한 문제와 재검증 범위**

| 관찰 | 조치와 결과 |
|---|---|
| 학습을 중단하자 MLflow에 유효 설정 파일이 남지 않았다 | 업로드 시점을 학습 시작으로 옮긴 뒤 파일을 다시 확인했다 |
| 부모 프로세스에만 SIGINT를 보내자 45초 안에 끝나지 않았다 | 상태는 `interrupted`로 기록됐다. 재검증은 `train.workers=0`으로 진행했다 |

두 번째 결과로는 워커를 켠 상태의 종료 시간을 보장할 수 없다.

## 6. 문서 반영 (W10)

W9 검증과 사용자 승인에 따라 1차 규격을 발행했다.

| 문서 | 반영 내용 |
|---|---|
| [학습 기록 설계](../../../specs/training/training-logging-design.md) | `0.1.0` 발행. 최초 설정 업로드 시점과 W9 확인 범위를 기록했다. |
| [MLflow 기록 규격](../../../specs/tracking/mlflow-tracking-spec.md) | `0.2.0`. 4절 재개 명령, 5.2절 식별 태그, 5.3절 아티팩트 규격을 갱신했다. |
| [학습 구조](../../../specs/training/training-architecture.md) | `0.2.0`. 모듈과 호출 순서, 설정, LibreYOLO 연동을 갱신했다. |
| [overview](../../../overview.md) | 5.1절 재개 명령. 5.2절 결과 경로. |
| [index](../../../index.md), [log](../../../log.md) | 페이지 상태와 작업 기록 |

## 7. 위험과 대응

| 위험 | 대응 |
|---|---|
| `flock`이 마운트된 폴더에서 동작하지 않는다 | `outputs/`는 로컬 디스크의 바인드 마운트다. W2 단위 테스트를 `lab`에서 돌려 확인한다. |
| 학습 체크포인트를 `model.weights`로 읽을 때 모델 계열마다 동작이 다르다 | 1차 검증은 YOLOX로 한다. 다른 계열은 쓸 때 확인한다. |
| 재개 모드 로거가 상위 클래스의 내부 상태(`_run_active`)에 의존한다 | LibreYOLO 버전을 올릴 때 다시 확인한다. [학습 구조 10.1절](../../../specs/training/training-architecture.md#101-mlflow-시험-결과-2026-11-26)의 점검 목록에 넣는다. |
| `scripts/training/train.py`가 길어진다 | 신규 학습과 재개를 함수로 나눈다. 계산과 파일 쓰기는 `src/training/`에 둔다. |

## 8. 미결 사항

아래는 1차 구현 전에 검토한 항목이다.
권장안을 1차 구현에 반영했다.

| # | 질문 | 권장안 | 영향 |
|---|---|---|---|
| 1 | 이전 가중치로 새 학습할 때 원래 실행의 `run_id`를 남길까? | `run.json`에 `source_run_id`를 남긴다. 가중치 경로의 폴더에 `run.json`이 있을 때만 채운다. | W3, W6 |
| 2 | 학습 시작 알림에 LibreYOLO callback을 써도 되나? | 쓴다. MLflow를 호출하지 않는 callback만 허용한다. 학습 구조 10절의 "쓰지 않음"을 고친다. | W3, W10 |
| 3 | 스윕 ID가 같은 초에 겹치면? | Hydra 타임스탬프에 마이크로초를 포함한다. | W8 |

## 9. 진행 현황

| ID | 상태 | 비고 |
|---|---|---|
| W1 | 완료 | `lab`에서 설정 조합 확인. 단위 테스트 2개 통과. |
| W2 | 완료 | `lab`에서 단위 테스트 3개 통과. 진입점 연결은 W5. |
| W3 | 완료 | `lab`에서 실행 기록과 시작 알림 테스트 통과. |
| W4 | 완료 | `lab`에서 로그 분리, 핸들러 해제, 이어 쓰기를 확인했다. |
| W5 | 완료 | 관련 단위 테스트 28개 통과. 서버 장애와 데이터 검사 실패를 실제 CLI에서 확인했다. |
| W6 | 완료 | `lab`에서 단위 테스트 4개 통과. |
| W7 | 완료 | 관련 단위 테스트 38개 통과. 실제 학습 재개 확인은 W9. |
| W8 | 완료 | 스윕 설정과 기록을 확인했다. 전체 pytest 51개 통과. |
| W9 | 완료 | 전체 pytest와 스모크 확인. 상세 결과는 5.4절. |
| W10 | 완료 | 설계 `0.1.0` 발행. 관련 문서와 목차를 갱신했다. |

상태 값은 `대기`, `진행`, `완료`, `보류`다.
작업을 마치면 상태와 검증 결과를 적는다.
