---
type: spec
version: "0.4.3"
tags: [architecture, training, libreyolo, hydra, mlflow]
phase: [1]
sources: ["wiki/specs/tracking/experiment-classification-log-design.md", "wiki/specs/tracking/ssot-spec.md", "../src/tracking/layout.py", "wiki/specs/adr/adr-0008-resized-ssd-training-copy.md", "wiki/records/libreyolo/libreyolo-models.md", "wiki/records/libreyolo/libreyolo-mlflow.md", "wiki/specs/training/training-logging-design.md", "wiki/specs/adr/adr-0002-scripts-by-output-stage.md", "wiki/specs/adr/adr-0003-training-run-naming.md", "wiki/specs/adr/adr-0004-short-run-dataset-names.md", "wiki/specs/adr/adr-0006-mlflow-experiment-names.md", "wiki/specs/adr/adr-0007-video-frames-image-root.md", "wiki/specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md", "wiki/specs/adr/adr-0009-experiment-classification-and-log-separation.md", "wiki/GLOSSARY.md", "../src/data/execution.py", "../configs/train/train.yaml", "../configs/train/experiment/smoke.yaml"]
created: 2026-11-26
updated: 2026-12-31
---

# Phase 1 학습 구조 설계

[학습 진입점](../../../../scripts/train/run_training.py)은 Hydra로 설정을 조합한다.
[학습 파이프라인](../../../../src/train/pipeline.py)은 실행 폴더를 정하고 데이터를 검사한다.
이후 LibreYOLO가 모델을 학습한다.

| 할 일 | 이 문서에서 확인할 내용 | 함께 볼 자료 |
|---|---|---|
| 학습 전 모델·데이터·에폭 확인 | [설정만 출력](#9-configuration-관리-구조) | [학습 명령](../../../../README.md#학습) |
| 학습 호출 경로 추적 | [함수 호출 순서](#7-함수-호출-관계) · [데이터 흐름](#8-데이터-흐름) | [LibreYOLO 연동](#10-libreyolo-연동-지점) |
| 중단된 학습 재개 | [실행 폴더의 파일](#현재-학습-실행의-기록-형식) | [재개 검사](training-logging-design.md#재개-설정-이력) |
| 결과 비교 | [실험과 실행](../../GLOSSARY.md#학습과-실험-기록) · [체크포인트](../../GLOSSARY.md#모델-비교) | [MLflow 기록 규격](../tracking/mlflow-tracking-spec.md) |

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
| F7 | 표본 데이터셋으로 스모크 학습을 한다 |

### 1.2 비기능 요구사항

| ID | 요구사항 |
|---|---|
| N1 | 모든 실행은 Docker `lab`에서 한다 |
| N2 | LibreYOLO 패키지 코드는 고치지 않는다 |
| N3 | Hydra와 OmegaConf는 `scripts/`에서만 쓴다 ([ADR-0002](../adr/adr-0002-scripts-by-output-stage.md)) |
| N4 | 같은 설정과 seed면 같은 데이터 순서로 학습한다 |
| N5 | 학습 결과 이름이 겹치면 덮어쓰지 않는다 |
| N6 | `data/raw/<데이터셋>`은 심볼릭 링크로 둔다. 직접 마운트하면 시작 전 탐색이 3분 이상 걸린다 ([LibreYOLO #1078](https://github.com/LibreYOLO/libreyolo/issues/1078)) |
| N7 | 데이터 로더 worker는 `forkserver`로 띄운다. MLflow run이 열린 채 fork하면 학습이 멈춘다 (10.1절) |
| N8 | run에 git 커밋과 수정 여부를 남긴다. 컨테이너에 git을 설치했다(2026-11-26) |

### 1.3 범위 밖

- 테스트 분할 평가와 checkpoint 비교: Phase 2.
- 추론과 API: Phase 2.
- 검출 외 작업: Phase 3.

## 2. 핵심 기능

1. 설정을 읽는다. 신규 학습 또는 재개를 선택한다.
2. 실행 폴더를 잠근다. 시도 상태와 실행 로그를 연다.
3. 데이터셋 YAML, COCO JSON, 원본 링크를 확인한다.
4. 코드·데이터·가중치 출처를 기록하고 학습한다.
5. 실행 상태를 보존한다. 지표와 가중치 경로를 출력한다.

## 3. 시스템 구성 요소

| 구성 요소 | 위치 | 역할 |
|---|---|---|
| 전처리 | `scripts/data/` 5개, `workflows.preparation`, `src/data/` | Phase 0. COCO 데이터셋과 YAML을 만든다. 110 프레임 추출과 이미지 축소를 포함한다 |
| 학습 스크립트 | `scripts/train/run_training.py` | Hydra 진입점. 설정을 값으로 풀어 라이브러리에 넘긴다 |
| 학습 라이브러리 | `src/train/` | 입력 검사, 신규 학습, 재개, LibreYOLO 호출 |
| 실험 기록 | [`src/tracking/`](../../../../src/tracking) | 실행 폴더, 출처, 설정 차이, MLflow 연동 |
| 학습 설정 | `configs/train/` | 모델, 학습 값, 기록 설정 |
| 데이터셋 설정 | `configs/data/<이름>.yaml` | `build_coco`가 만든다. 학습이 읽는다 |
| LibreYOLO | 패키지 `libreyolo==1.8.0` | 모델, 데이터 로딩, 학습 루프 |
| MLflow 클라이언트 | 패키지 `mlflow` (`libreyolo[mlflow]`) | 학습 중 서버로 기록한다 |
| MLflow 서버 | `docker/compose.yaml`의 `mlflow` 서비스 | 기록 저장, 웹 화면. DB는 SQLite 1개 |
| 결과 | `outputs/workspace/detect/<timestamp>/` | 실행 기록, 설정, 로그, 지표, 체크포인트. [실행명 규칙](../tracking/mlflow-tracking-spec.md#4-run-이름-규칙) |
| 스윕 | `outputs/workspace/sweeps/detect/<스윕 ID>/` | Hydra의 `multirun.yaml`. 작업별 기록은 각 실행 폴더에 둔다. |
| 기록 저장소 | `outputs/mlflow/` | `mlflow.db`, artifact 폴더 |

## 4. 디렉터리 구조

학습 실행에 쓰는 경로는 다음과 같다.

```
configs/
├── common.yaml            # 전처리·학습 공통 설정
├── data/                  # LibreYOLO 데이터셋 YAML
├── detection.yaml         # 추론·평가 공통 설정
├── eval/                  # 모델 레지스트리, 평가와 비교
├── infer/                 # 단독 추론
├── export/                # 추론용 모델 내보내기
├── prep/                  # 전처리 실행 설정
│   ├── sources/           # 소스별 분할 생성 설정
│   └── splits/            # 검토한 분할 계획
└── train/
    ├── train.yaml         # 기본 설정과 defaults
    ├── model/
    ├── tracking/
    └── experiment/
scripts/
├── _common/
│   └── cli.py             # Hydra 설정 변환, 콘솔 로그, 오류 종료, SIGTERM 처리, 워커 시작 방식
├── data/                  # 데이터 준비, 분할 변환, 검사와 메타데이터 생성
├── infer/                 # 단독 추론
├── eval/                  # 평가, 비교와 실행 색인
├── export/                # 추론용 모델 내보내기
├── review/fiftyone/       # 이미지 검수
└── train/
    └── run_training.py    # 학습 진입점. Hydra 설정을 읽고 train.pipeline을 부른다
src/
├── utils/                 # 도메인과 무관한 공용 함수. 프로젝트 패키지를 import하지 않는다
│   ├── file_io.py         # 파일 해시와 JSON·JSONL·CSV·YAML 입출력
│   ├── boxes.py           # 상자 좌표 변환과 IoU 계산
│   ├── visualizer.py      # 상자 그리기와 이미지 저장. 지금은 src에서 쓰지 않는다
│   └── logger.py          # 로그 파일 핸들러 연결과 해제
├── workflows/
│   ├── preparation.py     # 산출물별 전처리 절차
│   ├── detection.py       # 추론과 평가 연결
│   └── export.py          # 내보낼 모델과 원본 확인
├── data/
├── infer/                 # Phase 2 추론
├── eval/                  # Phase 2 평가
├── tracking/
│   ├── common.py          # MLflow 연결, 실험, 태그, 데이터셋, 모델 등록
│   ├── train.py           # LibreYOLO 학습 로거
│   ├── eval.py            # 평가 실행 기록과 무효 처리
│   ├── config_diff.py     # 기준 실행과의 설정 차이
│   ├── schema.py          # 분류, 태그와 지표 이름
│   ├── layout.py          # 실험명과 시각 폴더 배정
│   ├── run_index.py       # experiments.csv 갱신
│   ├── progress.py        # 에폭 지표 변환과 별칭 정리
│   ├── provenance.py      # 데이터·코드·가중치 출처
│   ├── rundir.py          # 실행 폴더, 잠금과 run.json 입출력
│   └── session.py         # 실행 기록 생성, 시도 상태와 로그 관리
└── train/
    ├── __init__.py
    ├── checks.py          # 사전 점검
    ├── resume.py          # 재개 잠금, 설정 복원과 검증
    ├── weights.py         # 가중치 경로, 다운로드와 체크포인트 보관
    ├── runner.py          # 학습 인자 만들기, LibreYOLO 호출
    └── pipeline.py        # 신규 학습과 재개 절차
weights/                  # 외부 사전 학습 원본
outputs/
├── workspace/detect/
│   ├── <timestamp>/       # 실행 1건. 종류는 run.json의 kind로 구분
│   ├── experiments.csv    # 자동 색인
│   └── EXPERIMENTS.md     # 수동 기록
├── fiftyone/audit/
│   ├── val/               # 품질·누출 검사
│   └── train/             # 학습 라벨 검수
├── workspace/sweeps/      # Hydra 다중 실행 설정
├── reports/               # 실행 색인과 분석 자료
├── models/                # 내보내기를 실행할 때 생성
└── mlflow/                # mlflow.db, artifacts/
docker/compose.yaml        # lab, mlflow, fiftyone 서비스
```

- `pyproject.toml`의 wheel 대상에 학습 패키지를 추가했다. 지금 대상은 `src/utils`, `src/data`, `src/train`, `src/infer`, `src/eval`, `src/tracking`, `src/workflows`다.
- 2026-12-11에 패키지 폴더 이름을 줄였다. `src/training` → `src/train`, `src/inference` → `src/infer`, `src/evaluation` → `src/eval`이다.
  같은 날 `scripts/training/train.py`를 `run_training.py`로 바꿨다.
  스크립트 폴더가 `sys.path` 맨 앞에 들어가서 `train.py`가 `train` 패키지를 가리기 때문이다.
  `scripts/`의 세 폴더에도 같은 이름을 쓴다.
  이전 날짜의 문서와 ADR은 이전 이름을 그대로 쓴다.
- `train` 그룹은 `libreyolo[fast-eval,mlflow,rfdetr-train]==1.8.0`이다.
  - `fast-eval`은 2026-11-30에 추가했다.
  - `rfdetr-train`과 `torch-hungarian==0.1.0rc0`은 2026-12-09에 추가했다.
  - `Dockerfile`에 `gcc`와 `libc6-dev`를 추가했다(2026-12-10). `torch-hungarian`이 Triton 컴파일에 쓴다.

## 5. 모듈별 책임

| 모듈 | 책임 |
|---|---|
| `scripts/train/run_training.py` | Hydra 설정과 오버라이드를 읽는다. 로그, SIGTERM, 워커 시작 방식을 설정한다. `train.pipeline`을 부른다. |
| `train.pipeline` | 신규 학습과 재개를 제어한다. 데이터를 검사하고 출처와 기준 가중치를 기록한다. 학습을 호출한다. |
| `train.checks` | 데이터셋 YAML, COCO JSON, 원본 링크를 확인한다. |
| `tracking.provenance` | 코드, 데이터, 가중치 해시와 LibreYOLO 버전을 수집한다. |
| [train.resume](../../../../src/train/resume.py) | 재개할 폴더를 잠근다. 설정, 버전, MLflow 실행과 체크포인트를 확인한다. |
| [train.weights](../../../../src/train/weights.py) | 가중치 경로를 해석한다. 공식 파일을 내려받고 전이 결과와 주기별 체크포인트를 보관한다. |
| `tracking.session` | 실행 기록을 만든다. 시도별 상태를 저장하고 로거와 실행 로그를 닫는다. |
| `tracking.rundir` | 폴더를 확보하고 `flock`을 건다. `run.json`을 원자적으로 갱신한다. |
| `utils.logger` | 로그 파일 핸들러를 연결하고 해제한다. 학습과 평가는 `log.txt`에 쓴다. |
| `train.runner` | LibreYOLO 모델을 만든다. 시작 콜백을 연결하고 학습한다. |
| `tracking.common` | 서버와 Run을 조회한다. 데이터셋과 모델을 등록한다. 학습과 평가의 공통 태그를 만든다. |
| `tracking.train` | LibreYOLO 학습 로거를 생성한다. 시작·재개·종료 시 실행 정보를 기록한다. |
| `tracking.schema` | 실행 이름, 태그 값, 모델 별칭과 지표 이름을 정의한다. |
| `tracking.config_diff` | 변경된 키를 찾는다. 실험 간 비교에서는 중첩 키를 펼친다. |

## 6. 모듈 간 의존성

```mermaid
flowchart LR
    S[scripts/train/run_training.py] --> C[scripts/_common]
    S --> SE[train.pipeline]
    S --> EP[eval.plots]
    SE --> LY[tracking.layout]
    SE & T --> PG[tracking.progress]
    RD --> RI[tracking.run_index]
    SE --> CK[train.checks]
    SE --> P[tracking.provenance]
    SE --> T[tracking.train]
    SE & T --> TC[tracking.common]
    SE & T & TC --> TS[tracking.schema]
    TC --> CD[tracking.config_diff]
    SE --> R[train.runner]
    SE & R --> W[train.weights]
    SE --> SS[tracking.session]
    SE & SS & T --> RD[tracking.rundir]
    SS --> RL[utils.logger]
    SS --> P & TS
    SE --> RE[train.resume]
    RE --> RD & P & TC & CD
    C --> H[(hydra / omegaconf)]
    S --> H
    T & TC --> M[(mlflow)]
    T --> L[(libreyolo)]
    R & W --> L
    P --> RD
    P & RE & CK & RD & SE & TC & CD --> U[utils.file_io]
    U & P & RE --> Y[(pyyaml)]
```

- `src/train/`은 `src/data/`를 import하지 않는다. 둘은 파일(YAML, `metadata.yaml`)로만 연결된다.
- 학습 모듈은 `tracking`과 `utils`를 사용한다.
- `tracking`은 프로젝트 외부의 학습 라이브러리를 `tracking.train`에서만 불러온다.
- `tracking.provenance.file_sha256`은 파일이 없으면 `None`을 돌려준다.
- `train.pipeline`이 학습 순서를 제어한다. `train.runner`는 가중치 처리를 `train.weights`에 맡긴다.
- `scripts/train/run_training.py`가 `eval.plots.save_training_curves`를 `train.pipeline`에 전달한다.
- `train.runner`, `train.weights`와 `tracking.train`이 `libreyolo`를 불러온다.

## 7. 함수 호출 관계

```mermaid
flowchart TD
    S["main (scripts/train/run_training.py): Hydra 설정 해석, 콘솔 로그·SIGTERM·워커 설정"]
    S --> RT[train.pipeline.run_training]
    RT -->|"resume이 null"| N["run_new: MLflow 확인, 새 폴더 확보 및 잠금"]
    RT -->|"resume에 폴더 지정"| RE["train.resume.prepare에서 잠금, 재개 검사와 설정 복원"]
    N --> A["tracking.session.training_attempt에서 시도 기록과 실행 로그 열기"]
    RE --> A
    A --> C["checks: 데이터 검사"]
    C --> P["tracking.provenance에서 출처 수집"]
    P --> T["tracking.train.make_run_loggers 호출"]
    T --> R["runner.train: LibreYOLO 호출"]
    R --> F["시도 결과와 설정 보존, 로거·로그 핸들러·잠금 해제"]
```

`tracking.train.make_run_loggers`가 실행에 맞는 로거를 준비한다.
신규 학습에서 MLflow와 확장 태그를 모두 켜면 모델과 데이터셋 정보를 준비한다.
로컬 학습은 확장 태그가 켜져 있어도 MLflow를 사용하지 않는다.
신규 학습은 MLflow를 쓸 때만 서버를 확인한다.
재개는 기존 Run ID가 있을 때 서버와 Run을 확인한다.
`train.resume.prepare`는 검증 전부터 학습 종료까지 폴더를 잠근다.
검증에 실패하면 새 재개 기록을 추가하지 않는다.
재개 후에는 최초 학습 설정과 달라진 최상위 키를 경고한다.
이때 `project`, `name`, `exist_ok`, `resume`은 제외한다.
최초 설정 파일은 신규 학습에서 저장한다.
재개 시도와 시작 에폭은 `run.json`에 추가한다.
학습 도중 예외가 나면 실패 단계와 종료 시각을 기록한다.
`train.pipeline.run_training`이 `run_new`와 `run_resume` 중 하나를 호출한다.
두 함수는 같은 모듈의 `_run_attempt`를 쓴다.
`_run_attempt`는 시도 한 번의 순서만 정한다. 세부 작업은 같은 모듈의 보조 함수가 맡는다.

| 보조 함수 | 하는 일 |
|---|---|
| `_attempt_provenance` | 데이터·코드 출처 태그와 시작 가중치의 경로·해시를 모은다 |
| `_baseline_path` | 새 학습에서 가중치를 옮겨 받을 때만 기준 가중치 경로를 정한다 |
| `_baseline_weights` | 첫 에폭 직전에 `provenance.baseline_weights`에 쓸 값을 만든다. 학습 중에 내려받은 가중치는 이때 해시를 채운다 |

[tracking.session](../../../../src/tracking/session.py)은 시도별 실패 단계와 중단 여부를 저장한다.
[학습 진입점](../../../../scripts/train/run_training.py) · [학습 흐름](../../../../src/train/pipeline.py) · [시도 상태](training-logging-design.md#시도-상태)

## 8. 데이터 흐름

```mermaid
flowchart TB
    subgraph HDD[HDD · /mnt/data1]
      RAW[(RAW_DATA_DIR<br/>읽기 전용)]
    end
    subgraph SSD[SSD · 프로젝트 폴더]
      DR[data/raw/&lt;데이터셋&gt;<br/>링크]
      FR[data/processed/raw/aihub110-frames-v1/<br/>110 추출 프레임]
      DI[data/processed/raw/&lt;합친 이름&gt;/images/<br/>폴더 링크]
      RS[data/processed/raw/&lt;축소본 이름&gt;/images/<br/>해상도 축소본]
      DP[data/processed/raw/&lt;이름&gt;/<br/>annotations/*.json<br/>metadata.yaml]
      DY[configs/data/&lt;이름&gt;.yaml]
    end
    RAW -.링크.-> DR
    DR -.링크.-> DI
    FR -.링크.-> DI
    DI -->|resize_dataset| RS
    DR -->|"① person, aihub101-ped*"| L[LibreYOLO COCODataset]
    DI -->|"② detect-person-all"| L
    RS -->|"③ detect-person-all-640"| L
    DY --> L
    DP --> L
    DP --> PV[provenance]
    SP[configs/prep/splits/*.splits.yaml] --> PV
    DVC[data/processed/raw/*.dvc] --> PV
    GIT[(git HEAD)] --> PV
    CFG[configs/train/*] --> S[scripts/train/run_training.py]
    S --> SE[train.pipeline]
    S --> EP[eval.plots]
    SE --> LY[tracking.layout]
    SE & T --> PG[tracking.progress]
    RD --> RI[tracking.run_index]
    SE --> L
    PV --> MT[MLflow tags]
    SE --> SS[tracking.session]
    SE & SS --> OUT[&lt;project&gt;/&lt;실행명&gt;/<br/>run.json, 설정, 로그]
    L --> OUT
    L --> ML[(MLflow<br/>params, metrics, artifacts)]
    MT --> ML
```

이미지 경로는 데이터셋 YAML의 루트에 따라 세 가지다.
아래 예시는 이미지의 저장 위치를 나타낸다.
공유본의 `images/`는 [원본 폴더](../data/dvc-tracking.md#2분할-v2)에 연결된다.

| # | 데이터셋 | 이미지 루트 | 읽는 장치 | 근거 |
|---|---|---|---|---|
| ① | `aihub101-person-s2-location-v1`, `aihub101-person-s3-location-v1` | `/app/data/raw` | HDD | [ADR-0001](../adr/adr-0001-coco-json-labels.md) |
| ② | `detect-person-all` | `data/processed/raw/<이름>/images/` | 원본은 HDD, 110 추출 프레임은 SSD | [ADR-0007](../adr/adr-0007-video-frames-image-root.md), 제안 |
| ③ | `detect-person-all-640` | `data/processed/raw/<이름>/images/` | SSD만 | [ADR-0008](../adr/adr-0008-resized-ssd-training-copy.md) |

- ①과 ②는 원본을 복사하지 않는다. 링크를 따라 읽는다.
- ③은 `resize_dataset`이 ②를 긴 변 640으로 줄여 복사한 것이다. 링크가 없다.
- 기존 혼합 학습 5건은 ③을 썼다. 아래 번호는 당시 실행명이다. [학습 실행 대조표](../../records/experiments/baseline-comparison-e50.md)
- HDD로 학습한 `run-001`은 첫 에폭에 6,061초가 걸렸다. ③으로 학습한 `run-002`는 에폭 중앙값이 472초다. 둘 다 `yolox-s`다.
- `checks`는 데이터셋과 관계없이 `data/raw/` 링크와 그 대상을 확인한다.
  그래서 ③으로 학습할 때도 HDD가 연결돼 있어야 한다.
- 라벨은 `data/processed/raw/<이름>/annotations/<분할>.json`에서 읽는다. 표본은 full을 smoke로 바꾼다.
- 학습은 `data/processed/`와 `configs/data/`를 읽기만 한다.

## 9. Configuration 관리 구조

프로젝트 루트에서 [학습 기본 설정](../../../../configs/train/train.yaml)에 [기준선 설정](../../../../configs/train/experiment/baseline.yaml)을 적용한다.
아래 명령은 최종 설정만 출력한다. 학습을 시작하지 않는다.

```bash
docker compose run --rm lab python scripts/train/run_training.py experiment=baseline --cfg job --resolve
```

출력에서 `model.id=yolox-s`, `data=aihub101-person-s2-location-v1`, `train.epochs=100`을 확인한다.
예를 들어 `experiment=baseline` 뒤에 `train.epochs=1`을 넣으면 목표 에폭이 1로 바뀐다.
설정 출력으로는 데이터 파일이 실제로 있는지 알 수 없다.
[데이터 검사](../../../../src/train/checks.py)는 학습 실행 시에 한다.

| 설정 | 기본값 |
|---|---|
| `model`, `tracking` | `yolox-s`, `mlflow` |
| `data`, `data_config_dir` | `aihub101-person-s2-location-v1`, `configs/data` |
| `task`, `project` | `detect`, `outputs/workspace/detect` |
| `experiment_name`, `resume` | 둘 다 `null` |
| `workers_start`, `seed` | `forkserver`, `0` |
| `train.epochs`, `train.batch`, `train.imgsz` | 100, 16, 640 |
| `train.workers`, `train.amp`, `train.patience` | 4, `true`, 50 |
| `train.eval_interval`, `train.save_period` | 10에폭, 10에폭 |

아래는 모델과 추적 설정의 주요 항목이다. [전체 추적 설정](../../../../configs/train/tracking/mlflow.yaml)

```yaml
# model/yolox-s.yaml
id: yolox-s
weights: weights/LibreYOLOXs.pt   # Python API는 모델 ID를 받지 않는다
```

```yaml
# model/yolo9_p2-s.yaml
id: yolo9_p2-s
weights: weights/LibreYOLO9s.pt   # 옮겨 받을 가중치
model_class: LibreYOLO9P2         # 빈 모델을 만들 LibreYOLO 클래스
size: s
```

- `model_class`가 없으면 `weights`에서 모델을 읽는다(`LibreYOLO(weights)`).
- `model_class`가 있으면 빈 모델을 만든다. `weights`를 `train(pretrained=...)`로 넘긴다.
  공개 가중치가 없는 모델에 쓴다. [yolo9_p2-s 가중치 옮겨 받기](../../records/libreyolo/libreyolo-models.md#yolo9_p2-s-가중치-옮겨-받기)
- 재개할 때는 `model_class`를 쓰지 않는다. `last.pt`에서 모델을 읽는다.
- `train.pretrained`는 지정할 수 없다. `model_class`로만 정한다.

```yaml
# tracking/mlflow.yaml
kind: mlflow
uri: http://mlflow:5000           # compose 서비스 이름
experiment: null                   # 실험명을 직접 지정할 때 사용
experiment_objective: baseline_train
log_artifacts: true               # false면 파일을 올리지 않는다
log_config: true                  # Hydra 설정을 config.yaml로 올린다
log_checkpoints: false            # 별도 요청한 실행에서만 best.pt를 올린다
log_system_metrics: true          # CPU·GPU 사용량을 System metrics에 기록한다
```

- 설정 그룹은 `model`, `tracking`, `experiment` 3개다.
- 설정 값은 아래 순서로 뒤의 값이 앞의 값을 덮어쓴다.
  1. `train.yaml`과 `model`/`tracking` 기본값 (`yolox-s`, `mlflow`, `aihub101-person-s2-location-v1`, 100 epoch)
  2. `experiment` 그룹(`smoke`, `baseline`, `p2_baseline`).
  3. 명령줄에서 지정한 값. 스모크 학습에 `tracking=mlflow`를 지정하면 학습 전에 중단한다.
  4. 재개(`resume=<실행 폴더>`)는 위 조합을 쓰지 않는다. 해당 폴더의 `.hydra/config.yaml`을 그대로 복원한다.
     예외: 학습 연장 값 `train.epochs`, `train.patience`는 함께 받는다. [학습 연장](training-logging-design.md#학습-연장)
- `tracking/none.yaml`은 MLflow 없이 학습한다. 서버가 꺼져 있을 때 쓴다. 스모크의 기본값이다.
- `tracking.log_system_metrics=false`면 시스템 지표만 끈다. [MLflow 기록 규격 5.1절](../tracking/mlflow-tracking-spec.md#51-params와-metrics)
- `project`를 지정하면 그 값을 결과 루트로 쓴다.
- 재개는 `resume=<실행 폴더>`로 요청한다.
  저장된 `.hydra/config.yaml`에서 학습 인자를 복원한다.
- `train:` 아래 키는 LibreYOLO `train()` 키워드와 같은 이름을 쓴다. 스크립트가 해석하지 않고 넘긴다.
- [스모크 설정](../../../../configs/train/experiment/smoke.yaml)은 `aihub101-person-mini-s2-location-v2`를 지정한다.
  이전 표본은 정리했다. [새 표본](../../../../README.md#한-에폭으로-동작-확인)의 이름을 `data`로 지정해 1에폭 학습한다.
  추적은 `none`만 허용한다. 결과 루트는 `outputs/workspace/detect/`다.
- `experiment/baseline.yaml`은 `aihub101-person-s2-location-v1`을 학습한다. 목적은 `baseline`이다.
  기본값은 100에폭, `mlflow`, `outputs/workspace/detect/`이다.
- [P2 기준 가중치 설정](../../../../configs/train/experiment/p2_baseline.yaml)은 가중치를 옮긴 뒤 0에폭에서 끝난다.
  `experiment=p2_baseline`으로 선택한다. 기본 데이터는 `detect-person-all-640-2split`이다. 기본 추적은 `none`이다.
- `experiment`를 고르지 않으면 `purpose`는 `manual`이다.
- Hydra 설정은 `--cfg job`으로 본다. MLflow Params에는 LibreYOLO 학습 인자를 기록한다. Hydra 설정 파일의 저장 조건은 [MLflow 기록 규격 5.3절](../tracking/mlflow-tracking-spec.md#53-artifacts)을 따른다.
- `--cache`는 설정에 두지 않는다. `false`로 고정한다(원본이 읽기 전용).
- 전처리와 학습은 `configs/common.yaml`을 공유한다.
  학습은 defaults에서 상위 폴더의 파일을 직접 읽는다.
- 학습의 `data`에는 표준 이름, 이전 이름, UID나 릴리스 키를 지정한다.
  `data=person-2split`과 `data=full/aihub101-person/s2-location/v1`은 같은 입력을 읽는다.
  [입력 검증](../../../../src/data/execution.py)은 등록된 데이터의 YAML과 이미지 루트, 라벨, 클래스를 대조한다.
  재개할 때는 저장한 학습·검증 입력의 UID와 지문도 확인한다.

> [!note] 갱신됨 (2026-12-07)
> 이전에는 `hydra.searchpath`에 `file://configs`를 지정했다.
> 그러면 `configs/data/`가 Hydra 설정 그룹 `data`로 잡힌다.
> 명령줄의 `data=<이름>`이 `Could not override 'data'` 오류로 실패했다.
> 당시 검색 경로 대신 `common.yaml` 링크를 두었다.

### Hydra 실행 기록

전처리와 학습은 Hydra 기록 설정을 공유한다.
학습은 스윕 경로를 별도로 지정한다.
아래 기본값은 Hydra 1.3 계열 기준이다.
[공통 설정](../../../../configs/common.yaml) · [Hydra 출력 디렉터리](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/working_directory/) · [다중 실행 경로](https://hydra.cc/docs/1.3/configure_hydra/workdir/) · [로그 설정](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/logging/)

| 항목 | Hydra 1.3 기본값 | 프로젝트 설정 |
|---|---|---|
| 단일 실행 경로 | `outputs/YYYY-MM-DD/HH-MM-SS/` | `hydra.run.dir=.` |
| 다중 실행 경로 (`-m`) | `multirun/YYYY-MM-DD/HH-MM-SS/<작업번호>/` | 학습은 `outputs/workspace/sweeps/detect/<스윕 ID>/` |
| 설정 파일 | 실행 경로 아래 `.hydra/`에 저장 | `hydra.output_subdir=null`로 저장 생략 |
| 작업 로그 | 콘솔과 `<작업명>.log`에 기록 | 프로젝트 로거를 쓰고 학습은 파일에도 기록 |
| 작업 디렉터리 | `version_base=None`이면 실행 위치 유지 | `hydra.job.chdir=false` |

Hydra 1.3.8 기본값으로 `run_training.py`를 실행하면 다음 파일이 생긴다.

```text
outputs/YYYY-MM-DD/HH-MM-SS/
├── run_training.log       # 작업 로그
└── .hydra/
    ├── config.yaml        # 조합된 작업 설정
    ├── hydra.yaml         # Hydra 자체 설정
    └── overrides.yaml     # 명령줄에서 바꾼 작업 설정
```

이 예시는 Hydra 기본 동작을 설명한다.
프로젝트는 자동 설정 저장과 기본 로그 출력을 끈다.
학습 코드가 직접 `.hydra/`에 설정을 쓰고 `log.txt`에 로그를 남긴다.

학습 스윕에서 Hydra는 `multirun.yaml`을 쓴다.
개별 작업의 기록은 해당 학습 폴더에서 확인한다.
실패한 작업이 있어도 나머지 작업을 계속한다.
모든 작업이 성공하면 `0`, 실패가 있으면 `1`로 끝난다.
[스윕 출력과 실패 처리](training-logging-design.md#스윕-출력과-실패-처리)

### 현재 학습 실행의 기록 형식

프로젝트와 LibreYOLO는 같은 실행 폴더에 쓴다.
학습과 스모크는 `outputs/workspace/detect/<timestamp>/`에 쓴다.

| 실행 폴더 안의 경로 | 내용 |
|---|---|
| `run.json` | 실행 ID, 시도 상태, 출처, MLflow Run ID |
| `log.txt` | 사전 검사, 초기화, 학습기 메시지, 오류, 종료 기록 |
| `.hydra/config.yaml`, `.hydra/overrides.yaml` | 현재 Hydra 설정과 최초 CLI 변경 내역 |
| `train_config.initial.yaml` | 최초 학습에 적용된 LibreYOLO 설정 |
| `progress.json` | 에폭당 한 줄의 JSON. 학습 손실과 검증한 에폭의 지표 |
| `artifacts/figures/loss_curve.png` | 에폭별 `train_loss` |
| `artifacts/figures/val_ap_curve.png` | `val_map50_95`를 기록한 에폭의 검증 곡선 |
| `profiling/resources.jsonl` | 이관한 학습 5건의 시각별 자원 사용량. 신규 실행의 필수 파일에서 제외 |
| `status.json` | LibreYOLO의 학습 상태 |
| `train_config.yaml` | LibreYOLO가 마지막으로 쓴 학습 설정 |
| `.hydra/validation.yaml` | 이관한 LibreYOLO 검증 설정 |
| `.hydra/config.pre-grouping.yaml` | 이관한 학습 5건의 MLflow 실험 통합 전 설정 |
| `weights/best.pt`, `weights/last.pt` | 최고 체크포인트와 마지막 체크포인트 |
| `weights/epoch-<NNNN>.pt` | 저장 주기에 따른 중간 체크포인트 |
| `weights/best-epoch-<NNNN>.pt` | 연장 전 구간에서 검증 지표가 가장 높았던 가중치 |
| `weights/last-epoch-<NNNN>.pt` | 학습 연장 직전 종료본. 학습 상태와 가중치를 함께 보존 |
| `.hydra/config_diff.json` | 신규 학습에서 MLflow 확장 태그를 쓸 때 생성한 설정 차이 |

[학습 진입점](../../../../scripts/train/run_training.py#L33)이 전달한 [곡선 저장 함수](../../../../src/eval/plots.py#L15)는
[학습 종료 처리](../../../../src/train/pipeline.py#L165)에서 `progress.json`을 읽는다.
값이 있는 지점만 그린다. 해당 지표가 없으면 그림을 만들지 않는다.
이관된 실행의 자원 기록에서 `step`은 수집 순서다. 학습 에폭과 직접 대응하지 않는다.
새 학습의 시스템 지표는 [MLflow](../tracking/mlflow-tracking-spec.md#51-params와-metrics)에서 확인한다.

데이터 검사 전에 설정과 실행 로그를 저장한다.
검사에서 실패한 실행의 상태는 `run.json`에서 확인한다.
기본 학습은 MLflow에 지표와 로그를 게시한다.
[게시 검증](../tracking/experiment-classification-log-design.md#실행-기록을-게시하는-순서)을 마친 파일은 작업 폴더에서 링크로 연다.
가중치는 기본으로 로컬 `weights/`에 둔다. 스모크 학습은 로컬에만 기록한다.
재개 지표는 같은 MLflow Run에 추가한다.
[학습 실행 기록 설계](training-logging-design.md) · [아티팩트 규격](../tracking/mlflow-tracking-spec.md#53-artifacts)

## 10. LibreYOLO 연동 지점

| 지점 | LibreYOLO API | 우리 쪽 | 비고 |
|---|---|---|---|
| 모델 생성 | `LibreYOLO(model_path)` | `runner.train` | 가중치 파일 경로를 넘긴다. `"yolox-s"`는 오류 |
| 학습 | `model.train(data, *, epochs, batch, imgsz, seed, project, name, resume, callbacks, loggers, **kwargs)` | `runner.train` | 프로젝트가 확보하고 잠근 폴더에 `exist_ok=True`를 적용한다. |
| 데이터 로딩 | `load_data_config`, `COCODataset` | 데이터셋 YAML | `annotations` 키가 있으면 COCO를 쓴다 |
| 실험 기록 | `libreyolo.training.MLflowLogger` | `tracking.train.TaggedMLflowLogger` | 상속해서 `_handle_start`, `_handle_end`를 확장한다. CLI에는 logger 옵션이 없다 |
| callback | `on_train_start` | `runner._TrainingCallback` | 실제 시작 에폭을 재개 기록에 쓴다. MLflow는 호출하지 않는다. |
| 이어하기 | `train(resume=<last.pt 경로>)` | `scripts/train/run_training.py resume=<실행 폴더>` | 중단 시 `weights/last.pt`에서 재개한다. 완료 후 연장 시 [종료본](training-logging-design.md#학습-연장)을 읽는다. `project`와 `name`은 선택한 폴더에서 정한다. |
| 검증 | `model.val(data, split=...)` | Phase 2 | Phase 1은 학습 중 val만 쓴다 |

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
> 1번, 2번, 3번과 MLflow Run 재개를 다시 확인한다.
> 재개 로거는 상위 클래스의 `_run_active`를 사용한다.
> 중단 시 최초 설정 업로드도 다시 확인한다.
> [W9 검증 결과](../../plans/phase_1/tracking/training-logging-plan.md#54-실행-결과-2026-12-05)

### 10.2 MLflow 서버 구성

[Compose 설정](../../../../docker/compose.yaml)의 `mlflow` 서비스를 줄여 적었다.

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
    - ${OUTPUTS_DIR}/mlflow:/mlflow
  ports:
    - "127.0.0.1:5000:5000"
```

- [Docker 호스트 경로](../../../../README.md#docker-호스트-경로)에서 `OUTPUTS_DIR`을 지정한다.
  `lab`은 이 경로를 `/app/outputs`로 읽는다.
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

- 기준선 학습은 `train_<데이터셋 약칭>`, 독립 평가는 `eval_<데이터셋 약칭>`에 기록한다.
- 스모크 학습은 로컬에만 기록한다. 재개하면 기존 실행 ID를 유지한다.
- `dataset`, `dataset_source`, `purpose` 태그로 데이터와 목적을 구분한다.
- 모델별 검색 예시는 `tags.model = 'yolox-s'`다.
  [MLflow 실험 구분](../tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)

스크립트는 출처, 학습 설정, 실행 식별자로 태그를 만든다.
주요 태그는 Git 전체 SHA, `run_id`, `run_dir`이다.
신규 학습에서만 태그를 기록한다.
[필수 태그 목록](../tracking/mlflow-tracking-spec.md#52-필수-tags)

## 11. 소프트웨어 아키텍처

2026-12-12의 코드 기준이다.

```mermaid
flowchart TB
    subgraph Entry[실행 층 · scripts/]
      CM[_common]
      subgraph SD[data/]
        B1[build_raw_manifest]
        B2[propose_splits]
        B4[extract_child_frames]
        B3[build_coco]
        B5[resize_dataset]
      end
      subgraph ST[train/]
        TR[run_training]
      end
    end
    subgraph Lib[라이브러리 층 · src/]
      WP[workflows.preparation]
      D[data/*]
      subgraph TRL[train/]
        SE[pipeline]
        CK[checks]
        RN[runner]
        WT[weights]
        RE[resume]
      end
      subgraph TKP[tracking/]
        PV[provenance]
        TK[train]
        TC[common]
        SS[session]
        RD[rundir]
      end
      subgraph UT[utils/]
        RL[logger]
      end
    end
    subgraph Cfg[설정 층 · configs/]
      CP[prep/]
      SP[prep/splits/<br/>분할 안]
      CD[data/<br/>데이터셋 YAML]
      CT[train/<br/>model, tracking, experiment]
    end
    subgraph Ext[외부]
      LY[LibreYOLO 1.8.0<br/>YOLOX · YOLOv9 · D-FINE · RF-DETR]
      MF[MLflow 서버<br/>compose 서비스]
      FS[(data/, outputs/, weights/)]
    end
    B1 & B2 & B3 & B5 & TR --> CM
    CP --> B1 & B2 & B3
    B1 & B2 & B3 & B4 & B5 --> WP
    WP --> D
    D --> FS
    B2 --> SP
    SP --> B3 & B4
    B3 & B5 --> CD
    CT --> TR
    CD --> TR
    TR --> SE
    SE --> CK & PV & TK & TC & RN & RD & RE & SS & WT
    RN --> WT
    RE --> RD & PV & TC
    PV & TK --> RD
    TK --> TC
    SS --> RD & RL & PV
    RN & TK & WT --> LY
    WT --> FS
    TC & TK --> MF
    RD & RL --> FS
    LY --> FS
```

- 실행 층은 과업별 폴더로 나뉜다. 전처리는 `scripts/data/`, 학습은 `scripts/train/`이다.
- [전처리 함수](../../../../src/workflows/preparation.py)는 단계별로 따로 호출한다.
  분할 안을 검토한 뒤 COCO 데이터셋을 만든다.
- 학습 진입점은 `train.pipeline.run_training`을 부른다.
  다른 학습 모듈은 `train.pipeline`이 부른다(6절).
- [공통 설정](../../../../scripts/_common/cli.py)의 `resolve_config`가 보간과 로그 설정을 맡는다.
- 전처리 진입점과 `compare_models`는 `exit_on_error`로 예상한 오류를 로그에 남기고 끝낸다. 사용법 오류는 종료 코드 2, 나머지는 1이다.
  실행 기록의 `command`는 `command_line()`으로 만든다.
- `extract_child_frames`와 `resize_dataset`은 `argparse`를 쓴다.
- Phase 2의 추론·평가 모듈은 [eval-inference-architecture](../evaluation/eval-inference-architecture.md)에 있다.
- `extract_child_frames`는 `configs/prep/splits/`의 `detect-person-all.splits.yaml`을 읽는다. 110 MP4에서 프레임을 `data/processed/raw/`에 추출한다.
- `resize_dataset`은 `data/processed/raw/<원본>/`을 읽는다. 새 데이터셋과 `configs/data/<이름>.yaml`을 만든다.
- 학습 모델은 `configs/train/model/`에서 고른다. 지금 7개(`yolox-s`, `yolox-m`, `yolo9-t`, `yolo9-s`, `yolo9_p2-s`, `dfine-s`, `rfdetr-s`)가 있다.
- RF-DETR은 `rfdetr-s.yaml`, `rfdetr-train` 의존성, `gcc`/`libc6-dev`까지 설정했다. [libreyolo-models](../../records/libreyolo/libreyolo-models.md#phase-1-설정-모델)

## 12. 결정 사항

아래 날짜는 각 결정을 적용한 시점이다.
2026-12-20부터 [현재 기록 규칙](../tracking/mlflow-tracking-spec.md#4-run-이름-규칙)을 따른다.

- [x] 2026-12-11에 [학습·평가 실험을 분리](../adr/adr-0009-experiment-classification-and-log-separation.md)했다.
- [x] [ADR-0011](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md)에 따라 실행 폴더와 표시 이름을 맞췄다.

아래는 초기 설정과 변경 이력이다.

- [x] MLflow 저장소: compose `mlflow` 서비스 + SQLite. 아티팩트는 `outputs/mlflow/artifacts/` (2026-11-26).
- [x] 컨테이너 git: 설치한다 (2026-11-26).
- [x] experiment 이름: `ped/aihub101/phase1` 형식 (2026-11-27). `person`으로 바꿈 (2026-12-06, [ADR-0004](../adr/adr-0004-short-run-dataset-names.md)). `person-detection`으로 바꿈 (2026-12-07, [ADR-0006](../adr/adr-0006-mlflow-experiment-names.md)).
- [x] tag 목록: `git_branch`, `model` 추가 (2026-11-27, 10.3절).
- [x] run 이름 규칙: `<모델>_<데이터셋>`, 겹치면 `-vN` (2026-11-29). `run-<번호 3자리>`로 바꿈 (2026-12-06, ADR-0004).
- [x] 결과 경로: 작업별 `outputs/runs/detect/<실행명>/` (2026-12-05, [ADR-0003](../adr/adr-0003-training-run-naming.md). ADR-0004가 대체).
- [x] 스모크는 2026-12-07에 별도 경로를 썼다. 지금은 같은 시각 폴더 규칙과 `tracking=none`을 쓴다.
- [x] 시스템 지표: MLflow 추적 시 기본 수집. `tracking.log_system_metrics`로 끈다 (2026-12-07).
- [x] 첫 학습의 기본 모델은 `yolox-s`였다(2026-11-29). [기준 모델은 미정이다](../../plans/phase_1/baseline/baseline-spec.md#2-기준-모델).
- [x] 공통 설정: `configs/common.yaml`로 옮겨 전처리·학습이 공유한다 (2026-11-29).
- [x] git 수정 상태: 학습을 막지 않고 `git_dirty=true` tag만 남긴다 (2026-11-29).

관련 페이지: [mlflow-tracking-spec](../tracking/mlflow-tracking-spec.md), [libreyolo-models](../../records/libreyolo/libreyolo-models.md), [libreyolo-mlflow](../../records/libreyolo/libreyolo-mlflow.md), [libreyolo-dataset-formats](../../records/libreyolo/libreyolo-dataset-formats.md)
