---
type: analysis
version: "0.1.5"
tags: [architecture, training, libreyolo, hydra, mlflow]
sources: ["wiki/phase_1/analyses/libreyolo-models.md", "wiki/phase_1/analyses/libreyolo-mlflow.md", "adr/adr-0002-scripts-by-output-stage.md"]
created: 2026-11-26
updated: 2026-12-05
---

# Phase 1 학습 구조 설계

> [!note] 상태: 확정 (2026-11-29)
> 사용자 검토로 12절의 미결 항목을 모두 확정했다.
> MLflow 기록 규격은 [mlflow-tracking-spec](../../requirements/mlflow-tracking-spec.md)에 적는다.

## 1. 요구사항

### 1.1 기능 요구사항

| ID | 요구사항 |
|---|---|
| F1 | `build_coco`가 만든 데이터셋으로 검출 모델을 학습한다 |
| F2 | 모델, 데이터셋, 학습 값을 설정 파일로 고른다 |
| F3 | 명령줄에서 설정 값을 덮어쓴다 |
| F4 | 학습 지표와 설정을 MLflow에 기록한다 |
| F5 | 데이터 출처와 코드 출처를 run에 붙인다 |
| F6 | 중단된 학습을 이어서 한다 |
| F7 | mini 데이터셋으로 빠른 확인 학습(smoke)을 한다 |

### 1.2 비기능 요구사항

| ID | 요구사항 |
|---|---|
| N1 | 모든 실행은 Docker `lab`에서 한다 |
| N2 | LibreYOLO 패키지 코드는 고치지 않는다 |
| N3 | Hydra와 OmegaConf는 `scripts/`에서만 쓴다 ([ADR-0002](../../../adr/adr-0002-scripts-by-output-stage.md)) |
| N4 | 같은 설정과 seed면 같은 데이터 순서로 학습한다 |
| N5 | 학습 결과 이름이 겹치면 덮어쓰지 않는다 |
| N6 | `data/raw/<데이터셋>`은 심볼릭 링크로 둔다. 직접 마운트하면 시작 전 탐색이 3분 이상 걸린다 ([LibreYOLO #1078](https://github.com/LibreYOLO/libreyolo/issues/1078)) |
| N7 | 데이터 로더 worker는 `forkserver`로 띄운다. MLflow run이 열린 채 fork하면 학습이 멈춘다 (10.1절) |
| N8 | run에 git 커밋과 수정 여부를 남긴다. 컨테이너에 git을 설치했다(2026-11-26) |

### 1.3 범위 밖

- 테스트 분할 평가와 checkpoint 비교: Phase 3.
- 추론과 API: Phase 2.
- 검출 외 작업: Phase 4.

## 2. 핵심 기능

1. 학습 실행: 설정을 읽고 LibreYOLO `train()`을 부른다.
2. 사전 점검: 데이터셋 YAML, COCO JSON, `data/raw/` 링크를 확인한다.
3. 출처 수집: 데이터셋 `metadata.yaml`, 분할 파일 해시, git 커밋을 모은다.
4. 실험 기록: `MLflowLogger`를 만들고 출처를 tag로 붙인다.
5. 결과 요약: 최종 지표와 가중치 경로를 로그에 남긴다.

## 3. 시스템 구성 요소

| 구성 요소 | 위치 | 역할 |
|---|---|---|
| 전처리 | `scripts/` 3개, `src/data/` | Phase 0. COCO 데이터셋과 YAML을 만든다 |
| 학습 스크립트 | `scripts/train.py` | Hydra 진입점. 설정을 값으로 풀어 라이브러리에 넘긴다 |
| 학습 라이브러리 | `src/training/` | 점검, 출처, 기록, 실행. Hydra를 모른다 |
| 학습 설정 | `configs/train/` | 모델, 학습 값, 기록 설정 |
| 데이터셋 설정 | `configs/data/<이름>.yaml` | `build_coco`가 만든다. 학습이 읽는다 |
| LibreYOLO | 패키지 `libreyolo==1.8.0` | 모델, 데이터 로딩, 학습 루프 |
| MLflow 클라이언트 | 패키지 `mlflow` (`libreyolo[mlflow]`) | 학습 중 서버로 기록한다 |
| MLflow 서버 | `compose.yaml`의 `mlflow` 서비스 | 기록 저장, 웹 화면. DB는 SQLite 1개 |
| 결과 | `outputs/runs/<run>/` | 가중치, `metrics.jsonl`, `train_config.yaml`. 현재 경로다. [ADR-0003](../../../adr/adr-0003-training-run-naming.md) 구현 후 `outputs/runs/detect/<run>/` |
| 기록 저장소 | `outputs/mlflow/` | `mlflow.db`, artifact 폴더 |

## 4. 디렉터리 구조

`+`는 Phase 1에서 추가한 것이다(커밋 `3eec18f`, 2026-11-30).

```
configs/
├── common.yaml            # + configs/prep/common.yaml에서 이동. 전처리·학습 공통
├── data/                  # build_coco 산출물 (기존)
├── prep/                  # 전처리 설정 (기존)
└── train/                 # +
    ├── train.yaml         # + 기본 설정. defaults 목록
    ├── model/             # + yolox-s.yaml, yolo9-t.yaml ...
    ├── tracking/          # + mlflow.yaml, none.yaml
    └── experiment/        # + smoke.yaml, baseline.yaml
scripts/
├── _common.py             # 기존. setup_logging, to_args
└── train.py               # +
src/
├── data/                  # 기존
└── training/              # +
    ├── __init__.py
    ├── checks.py          # 사전 점검
    ├── provenance.py      # 데이터·코드 출처
    ├── tracking.py        # MLflowLogger 상속 클래스
    └── runner.py          # LibreYOLO 호출
outputs/
├── runs/                  # 학습 결과
└── mlflow/                # + mlflow.db, artifacts/
compose.yaml               # + mlflow 서비스
```

- `pyproject.toml`의 wheel 대상에 `src/training`을 추가했다.
- `train` 그룹은 `libreyolo[fast-eval,mlflow]==1.8.0`이다. `fast-eval`은 2026-11-30에 추가했다.

## 5. 모듈별 책임

| 모듈 | 책임 | 하지 않는 것 |
|---|---|---|
| `scripts/train.py` | Hydra 설정 읽기, 값 풀기, worker 시작 방식 지정, 함수 순서대로 호출, 종료 코드 | 계산, 파일 쓰기 |
| `training.checks` | 데이터셋 YAML과 COCO JSON 존재 확인. `data/raw/` 항목이 링크인지 확인 | 이미지 열기 |
| `training.provenance` | `metadata.yaml` 읽기, 분할 파일 해시, `git` 명령으로 커밋, 브랜치, 수정 여부 | MLflow 호출 |
| `training.tracking` | `MLflowLogger` 상속. run을 연 직후 tag와 `config.yaml`을 올린다. 끝날 때 `metrics.jsonl`을 올린다. `best.pt`는 상위 클래스가 올린다 | 학습 실행 |
| `training.runner` | 가중치 경로로 모델 생성, `train()` 호출, 결과 dict 반환. run 이름 충돌 처리 | 설정 해석 |

## 6. 모듈 간 의존성

```mermaid
flowchart LR
    S[scripts/train.py] --> C[scripts/_common]
    S --> CK[training.checks]
    S --> P[training.provenance]
    S --> T[training.tracking]
    S --> R[training.runner]
    C --> H[(hydra / omegaconf)]
    S --> H
    T --> M[(mlflow)]
    T --> L[(libreyolo)]
    R --> L
    CK --> Y[(pyyaml)]
    P --> Y
```

- `src/training/`은 `src/data/`를 import하지 않는다. 둘은 파일(YAML, `metadata.yaml`)로만 연결된다.
- `src/training/` 모듈끼리는 서로 import하지 않는다. 스크립트가 반환값을 다음 함수로 넘긴다.
- `libreyolo`는 `tracking`과 `runner`만 import한다.

## 7. 함수 호출 관계

```mermaid
sequenceDiagram
    participant U as 사용자
    participant S as scripts/train.py
    participant CK as checks
    participant P as provenance
    participant T as tracking
    participant R as runner
    participant L as LibreYOLO
    U->>S: python scripts/train.py data=... model=...
    S->>S: to_args(cfg)
    S->>S: set_start_method("forkserver")
    S->>CK: check_dataset(data_yaml, raw_dir)
    CK-->>S: dataset_dir
    S->>P: collect(dataset_dir, repo_dir)
    P-->>S: tags (dict)
    S->>S: tags에 model, purpose 추가
    S->>R: free_run_name(project, name)
    R-->>S: name
    S->>T: make_loggers(tracking, experiment, name, tags, config)
    T-->>S: loggers
    S->>R: train(weights, data_yaml, options, loggers)
    R->>L: LibreYOLO(weights).train(data, ..., loggers)
    L-->>T: on_train_start → start_run, log_params, set_tags
    L-->>T: on_train_epoch_end → log_metrics
    L-->>T: on_train_end → log_artifact, end_run
    L-->>R: result dict
    R-->>S: result
    S->>U: 지표, 가중치 경로 로그
```

함수 시그니처 안:

```python
# training/checks.py
def check_dataset(data_yaml: Path, raw_dir: Path) -> Path

# training/provenance.py
def collect(dataset_dir: Path, repo_dir: Path) -> dict[str, str]

# training/tracking.py
class TaggedMLflowLogger(MLflowLogger): ...
def make_loggers(kind: str, experiment: str | None, run_name: str,
                 tags: dict[str, str], options: dict,
                 config: dict | None = None) -> list

# training/runner.py
def free_run_name(project: Path, name: str) -> str
def train(weights: Path, data_yaml: Path, options: dict, loggers: list) -> dict
```

tag는 callback으로 붙이지 않는다. 이유는 10.1절의 2번이다.

## 8. 데이터 흐름

```mermaid
flowchart TB
    RAW[(RAW_DATA_DIR<br/>읽기 전용)] -.링크.-> DR[data/raw/&lt;데이터셋&gt;]
    subgraph Phase0[Phase 0]
      DP[data/processed/&lt;이름&gt;/<br/>annotations/*.json<br/>metadata.yaml]
      DY[configs/data/&lt;이름&gt;.yaml]
    end
    DR --> L[LibreYOLO COCODataset]
    DY --> L
    DP --> L
    DP --> PV[provenance]
    SP[configs/data/*.splits.yaml] --> PV
    GIT[(git HEAD)] --> PV
    CFG[configs/train/*] --> S[scripts/train.py]
    S --> L
    PV --> MT[MLflow tags]
    L --> OUT[outputs/runs/&lt;run&gt;/<br/>weights, metrics.jsonl]
    L --> ML[(MLflow<br/>params, metrics, artifacts)]
    MT --> ML
```

- 이미지는 `data/raw/` 링크를 따라 원본에서 읽는다. 복사하지 않는다 ([ADR-0001](../../../adr/adr-0001-coco-json-labels.md)).
- 라벨은 `data/processed/<이름>/annotations/<분할>.json`에서 읽는다.
- 학습은 `data/processed/`와 `configs/data/`를 읽기만 한다.

## 9. Configuration 관리 구조

`configs/train/train.yaml`의 현재 내용이다(2026-12-05 확인).

```yaml
defaults:
  - /common@_here_             # configs/common.yaml. 로그 설정, Hydra 출력 끄기 공유
  - model: yolox-s
  - tracking: mlflow
  - _self_
  - optional experiment: null

hydra:
  searchpath:
    - file://configs

data: aihub101-ped-v2          # configs/data/<data>.yaml
data_config_dir: configs/data
raw_dir: data/raw
name: ${model.id}_${data}      # run 이름. 겹치면 -v2, -v3
purpose: manual                # MLflow purpose tag. experiment 그룹이 바꾼다
workers_start: forkserver      # 10.1절 1번
project: outputs/runs
resume: false
seed: 0
train:                         # LibreYOLO train()에 그대로 넘긴다
  epochs: 100
  batch: 16
  imgsz: 640
  workers: 4
  amp: true
  patience: 50
```

`model/yolox-s.yaml`과 `tracking/mlflow.yaml` 안:

```yaml
# model/yolox-s.yaml
id: yolox-s
weights: weights/LibreYOLOXs.pt   # Python API는 모델 ID를 받지 않는다
```

```yaml
# tracking/mlflow.yaml
kind: mlflow
uri: http://mlflow:5000           # compose 서비스 이름
experiment: ped/aihub101/phase1   # 과제/데이터셋/단계. 10.3절
log_artifacts: true               # false면 파일을 올리지 않는다
log_config: true                  # Hydra 설정을 config.yaml로 올린다
log_checkpoints: true             # best.pt를 올린다
```

- 설정 그룹은 `model`, `tracking`, `experiment` 3개다.
- `tracking/none.yaml`은 MLflow 없이 학습한다. 서버가 꺼져 있을 때 쓴다.
- `train:` 아래 키는 LibreYOLO `train()` 키워드와 같은 이름을 쓴다. 스크립트가 해석하지 않고 넘긴다.
- `experiment/smoke.yaml`은 `data=aihub101-ped-mini`, `purpose=smoke`, `train.epochs=1`로 덮어쓴다.
- `experiment/baseline.yaml`은 `data=aihub101-ped-v2`, `purpose=baseline`으로 덮어쓴다.
- `experiment`를 고르지 않으면 `purpose`는 `manual`이다.
- Hydra 설정은 `--cfg job`으로 본다. MLflow Params에는 LibreYOLO 학습 인자를 기록한다. Hydra 설정 파일의 저장 조건은 [MLflow 기록 규격 5.3절](../../requirements/mlflow-tracking-spec.md#53-artifacts)을 따른다.
- `--cache`는 설정에 두지 않는다. `false`로 고정한다(원본이 읽기 전용).
- 전처리와 학습은 `configs/common.yaml`을 공유한다(`hydra.searchpath`에 `file://configs` 지정).

### Hydra 실행 기록

전처리와 학습은 현재 같은 Hydra 기록 설정을 쓴다.
아래 기본값은 Hydra 1.3 계열 기준이다.
[공통 설정](../../../../configs/common.yaml) · [Hydra 출력 디렉터리](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/working_directory/) · [다중 실행 경로](https://hydra.cc/docs/1.3/configure_hydra/workdir/) · [로그 설정](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/logging/)

| 항목 | Hydra 1.3 기본값 | 프로젝트 설정 |
|---|---|---|
| 단일 실행 경로 | `outputs/YYYY-MM-DD/HH-MM-SS/` | `hydra.run.dir=.` |
| 다중 실행 경로 (`-m`) | `multirun/YYYY-MM-DD/HH-MM-SS/<작업번호>/` | 기본 경로 사용 |
| 설정 파일 | 실행 경로 아래 `.hydra/`에 저장 | `hydra.output_subdir=null`로 저장 생략 |
| 작업 로그 | 콘솔과 `<작업명>.log`에 기록 | 자체 로거로 콘솔에 기록 |
| 작업 디렉터리 | `version_base=None`이면 실행 위치 유지 | `hydra.job.chdir=false` |

Hydra 1.3.8 기본값으로 `train.py`를 실행하면 다음 파일이 생긴다.

```text
outputs/YYYY-MM-DD/HH-MM-SS/
├── train.log              # 작업 로그
└── .hydra/
    ├── config.yaml        # 조합된 작업 설정
    ├── hydra.yaml         # Hydra 자체 설정
    └── overrides.yaml     # 명령줄에서 바꾼 작업 설정
```

`build_coco.py`의 작업 로그 이름은 `build_coco.log`다.
다중 실행에서는 작업 번호가 0부터 시작한다.
각 작업 폴더에 해당 설정과 로그를 쓴다.

> [!note] 갱신됨
> 이전 제안은 Hydra의 날짜별 경로 사용을 검토했다.
> 최신 초안은 프로젝트가 학습 폴더와 로그를 관리하도록 제안한다.
> 전처리 기록은 별도 검토 항목이다.
> [실행 기록 설계 초안](training-logging-design.md)

### 현재 학습 실행의 기록 형식

LibreYOLO는 `outputs/runs/<실행명>/`에 쓴다.
아래는 완료된 `smoke-v2` 실행에서 확인한 파일이다.

| 실행 폴더 안의 경로 | 내용 |
|---|---|
| `train.log` | LibreYOLO의 진행 메시지와 경고 |
| `metrics.jsonl` | 한 줄에 한 에폭의 지표를 담은 JSON 객체 |
| `status.json` | 학습 실행 상태 |
| `train_config.yaml` | LibreYOLO 학습 설정 |
| `val/config.yaml` | 검증 설정 |
| `weights/best.pt`, `weights/last.pt` | 최고 성능과 마지막 체크포인트 |

기본 설정에서는 MLflow에도 기록한다.
MLflow Run을 열면 변수 참조를 해석한 학습 설정을 `config.yaml`로 올린다.
학습 중에는 지표를 기록한다.
종료 시 업로드하는 파일은 [MLflow 기록 규격 5.3절](../../requirements/mlflow-tracking-spec.md#53-artifacts)을 따른다.
데이터 검사에서 실패하면 MLflow run을 열기 전에 종료한다.
이때 오류는 콘솔에 남는다. [학습 스크립트](../../../../scripts/train.py)

전환안은 [실행 기록 설계 초안](training-logging-design.md)에 정리했다.

## 10. LibreYOLO 연동 지점

| 지점 | LibreYOLO API | 우리 쪽 | 비고 |
|---|---|---|---|
| 모델 생성 | `LibreYOLO(model_path)` | `runner.train` | 가중치 파일 경로를 넘긴다. `"yolox-s"`는 오류 |
| 학습 | `model.train(data, *, epochs, batch, imgsz, seed, project, name, resume, callbacks, loggers, **kwargs)` | `runner.train` | `exist_ok`는 `resume` 값을 따른다. 신규 학습은 `False`다 |
| 데이터 로딩 | `load_data_config`, `COCODataset` | 데이터셋 YAML | `annotations` 키가 있으면 COCO를 쓴다 |
| 실험 기록 | `libreyolo.training.MLflowLogger` | `tracking.TaggedMLflowLogger` | 상속해서 `_handle_start`, `_handle_end`를 확장한다. CLI에는 logger 옵션이 없다 |
| callback | `on_train_start`, `on_train_epoch_end`, `on_train_end`, `on_train_exception` | 쓰지 않음 | 앞의 세 hook 예외는 학습을 끝낸다. logger 예외는 그 logger만 끈다 |
| 이어하기 | `train(resume=True)` | `scripts/train.py resume=true` | 같은 run 이름을 쓴다 |
| 검증 | `model.val(data, split=...)` | Phase 3 | Phase 1은 학습 중 val만 쓴다 |

> [!warning] 알려진 제약
> `load_data_config`는 COCO를 써도 분할 이미지 폴더를 탐색한다.
> `data/raw/` 항목이 링크면 탐색 결과가 0장이고 빠르다.
> 이 동작에 기대므로 `checks`가 링크인지 확인한다. ([#1078](https://github.com/LibreYOLO/libreyolo/issues/1078))

### 10.1 MLflow 시험 결과 (2026-11-26)

조건: mini 데이터셋, yolox-s, 1 epoch, mlflow 3.18.0, 로컬 SQLite.
시험 코드는 `data/interim/mlflow-test/train_mlflow.py`다. 이 폴더는 지워질 수 있다.

기록된 것: params 84개, epoch마다 metrics 37개, tag 4개.

| # | 문제 | 원인 | 해결 |
|---|---|---|---|
| 1 | `workers=4`면 학습이 멈춘다. 오류 없이 멈춘다. 2번 재현했다 | MLflow run이 열린 상태에서 worker를 fork한다. 자식 프로세스가 잠긴 lock을 물려받는다 | `torch.multiprocessing.set_start_method("forkserver")`. `workers=4`로 정상 종료했다 |
| 2 | callback으로 tag를 붙이면 MLflow 기록이 꺼진다. 학습은 계속된다 | callback이 logger보다 먼저 실행된다. `set_tags`가 run을 먼저 연다. logger의 `start_run`이 실패한다 | `MLflowLogger`를 상속한다. `super()._handle_start()` 뒤에 `set_tags`를 부른다 |
| 3 | artifact가 `train_config.yaml` 1개만 올라간다 | logger는 `results.csv`, `summary.json`을 찾는다. 1.8.0은 `metrics.jsonl`을 쓴다 | 상속한 logger가 `metrics.jsonl`, `weights/best.pt`를 올린다 |
| 4 | `Bad git executable` 경고가 나온다 | slim 이미지에 git이 없다 | 이미지에 git을 설치했다 |
| 5 | `LibreYOLO("yolox-s")`가 실패한다 | Python API는 가중치 경로를 받는다. 모델 ID는 CLI만 받는다 | 설정에 `weights` 경로를 둔다 |

> [!note] LibreYOLO 버전을 올릴 때
> 1번, 2번, 3번을 다시 확인한다. 고쳐졌으면 우회 코드를 지운다.

### 10.2 MLflow 서버 구성

`compose.yaml`의 현재 `mlflow` 서비스를 줄여 적었다(2026-12-05 확인).

```yaml
mlflow:
  image: vision-lab                 # lab과 같은 이미지. mlflow 버전이 자동으로 같다
  command:
    - mlflow
    - server
    - --backend-store-uri
    - sqlite:////mlflow/mlflow.db
    - --artifacts-destination
    - /mlflow/artifacts
    - --serve-artifacts
    - --host
    - 0.0.0.0
    - --port
    - "5000"
    - --allowed-hosts
    - "mlflow:5000,localhost:5000,127.0.0.1:5000"
  volumes:
    - ./outputs/mlflow:/mlflow
  ports:
    - "127.0.0.1:5000:5000"
```

- 학습 컨테이너는 MLflow 서비스 한 곳에 기록을 보낸다.
- SQLite는 쓰기 작업을 한 번에 하나씩 처리한다.
  동시 학습에서는 쓰기 요청이 서로 대기할 수 있다.
  [SQLite 동시 쓰기](https://sqlite.org/wal.html#concurrency)
- 포트는 `127.0.0.1`에만 연다. 원격에서는 SSH 포트 포워딩으로 접속한다.
  예: `ssh -N -L 5000:127.0.0.1:5000 <계정>@<서버>`
- 서버는 `lab`과 같은 `vision-lab` 이미지를 쓴다. 그래서 `mlflow` 버전이 같다.
- 서버를 띄우기 전에 `lab` 이미지를 빌드한다(`docker compose build lab`).
- `--allowed-hosts`는 접속을 허용할 호스트 이름이다. 학습 컨테이너는 `mlflow:5000`으로 접속한다.

### 10.3 experiment 이름과 tag

근거: MLflow 공식 문서와 Databricks 문서, 실험 관리 가이드 (2026-11-27 조사).

- MLflow experiment에는 폴더 계층이 없다. 계층은 이름으로 만든다.
- 형식은 `<과제>/<데이터셋>/<단계>`다. 예: `ped/aihub101/phase1`.
- 데이터셋 버전은 experiment 이름에 넣지 않는다. tag로 구분한다.
- run은 폴더로 나누지 않는다. tag로 걸러서 본다. 예: `tags.model = "yolox-s"`.

| tag | 값 예 | 만드는 곳 |
|---|---|---|
| `git_commit` | `02e919e` | `provenance` |
| `git_branch` | `refactor/hydra-config` | `provenance` |
| `git_dirty` | `true`, `false` | `provenance` |
| `dataset` | `aihub101-ped-v2` | `provenance` (`metadata.yaml`) |
| `split_hash` | 분할 파일 해시 | `provenance` |
| `model` | `yolox-s` | `scripts/train.py` (`model.id`) |
| `purpose` | `manual`(기본), `smoke`, `baseline` | `scripts/train.py` (`purpose` 값. `experiment` 그룹이 바꾼다) |

- `provenance`는 데이터와 코드 출처만 만든다. `model`과 `purpose`는 설정에서 온다.
- `scripts/train.py`가 두 dict를 합쳐 `make_loggers`에 넘긴다.

## 11. 소프트웨어 아키텍처

```mermaid
flowchart TB
    subgraph Entry[실행 층 · scripts/]
      B1[build_raw_manifest]
      B2[propose_splits]
      B3[build_coco]
      TR[train]
    end
    subgraph Lib[라이브러리 층 · src/]
      D[data/*]
      subgraph TRL[training/]
        CK[checks]
        PV[provenance]
        TK[tracking]
        RN[runner]
      end
    end
    subgraph Cfg[설정 층 · configs/]
      CP[prep/]
      CD[data/]
      CT[train/]
    end
    subgraph Ext[외부]
      LY[LibreYOLO 1.8.0]
      MF[MLflow 서버<br/>compose 서비스]
      FS[(data/, outputs/)]
    end
    CP --> B1 & B2 & B3
    B1 & B2 & B3 --> D
    D --> FS
    B3 --> CD
    CT --> TR
    CD --> TR
    TR --> CK & PV & TK & RN
    RN --> LY
    TK --> LY
    TK --> MF
    LY --> FS
```

## 12. 결정 사항

- [x] MLflow 저장소: compose `mlflow` 서비스 + SQLite. artifact는 `outputs/mlflow/artifacts/` (2026-11-26).
- [x] 컨테이너 git: 설치한다 (2026-11-26, 커밋 `e7208a2`).
- [x] experiment 이름: `ped/aihub101/phase1` 형식 (2026-11-27, 10.3절).
- [x] tag 목록: `git_branch`, `model` 추가 (2026-11-27, 10.3절).
- [x] run 이름 규칙: `<모델>_<데이터셋>`, 겹치면 `-vN` (2026-11-29).
- [x] 결과 경로: 작업별 `outputs/runs/detect/<run>/`. 아직 구현 전이다 (2026-12-05, [ADR-0003](../../../adr/adr-0003-training-run-naming.md)).
- [x] 첫 기준 모델: `yolox-s` (2026-11-29).
- [x] 공통 설정: `configs/common.yaml`로 옮겨 전처리·학습이 공유한다 (2026-11-29).
- [x] git 수정 상태: 학습을 막지 않고 `git_dirty=true` tag만 남긴다 (2026-11-29).

관련 페이지: [mlflow-tracking-spec](../../requirements/mlflow-tracking-spec.md), [libreyolo-models](libreyolo-models.md), [libreyolo-mlflow](libreyolo-mlflow.md), [libreyolo-dataset-formats](../../phase_0/concepts/libreyolo-dataset-formats.md)
