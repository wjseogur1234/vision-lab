---
type: spec
version: "0.5.2"
tags: [architecture, inference, evaluation, metadata]
phase: [2]
sources: ["wiki/specs/evaluation/qualitative-evaluation.md", "../src/tracking/layout.py", "../src/tracking/mlflow_views.py", "../src/tracking/eval.py", "../src/eval/pipeline.py", "../src/eval/inputs.py", "wiki/specs/training/training-architecture.md", "wiki/specs/adr/adr-0002-scripts-by-output-stage.md", "wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/plans/phase_2/roadmap/phase2-plan.md", "wiki/specs/evaluation/evaluation-protocol.md", "wiki/specs/data/metadata-schema.md", "wiki/specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md", "wiki/records/experiments/baseline-evaluation-report.md", "wiki/GLOSSARY.md", "../src/data/execution.py", "../src/data/fingerprint.py", "../src/data/registry.py"]
created: 2026-12-11
updated: 2027-01-01
---

# Phase 2 추론·평가 구조 설계

[추론](../../GLOSSARY.md#추론과-짝짓기)은 이미지에서 예측을 만든다.
평가는 저장한 예측을 정답과 대조한다.
모델을 다시 실행할지는 바꾸려는 조건에 따라 정한다.
기본 설정에서는 MLflow 게시 후 작업 파일을 링크로 교체한다.
[Run ID로 입력을 지정](../../../../README.md#실험-파일-저장과-복원)할 수 있다.

| 바꾸려는 조건 | 실행 방법 | 결과 확인 |
|---|---|---|
| 모델, 입력 크기, 예측 수집 하한, 추론 IoU | [추론부터 다시 실행](../../../../README.md#기존-가중치-평가) | [이미지별 예측](#52-추론-결과-predictionsjson) |
| 평가 신뢰도, 짝짓기 IoU, 메타데이터 | [기존 예측 재사용](#기존-예측-재사용) | [평가 실행 폴더](#53-평가-실행-폴더) |
| 같은 조건에서 비교할 두 평가 | [비교 실행](../../../../README.md#두-평가-실행-비교) | [변화량과 이미지별 판정](#56-비교-폴더) |

[계획](../../plans/phase_2/roadmap/phase2-plan.md) · [요구사항](../../plans/phase_2/evaluation/evaluation-spec.md) · [학습 구조](../training/training-architecture.md)

> [!note] 갱신됨 (2026-12-20)
> 아래는 현재 구현한 배치 추론·평가·비교와 모델 내보내기 구조다.
> [추론 API](../../plans/phase_2/inference/inference-api-spec.md)는 설계 단계다.
> 파일 형식(5절)은 여러 모듈이 함께 읽는다.

## 1. 원칙

- [ADR-0002](../adr/adr-0002-scripts-by-output-stage.md)를 따른다. Hydra·OmegaConf는 `scripts/`에서만 쓴다.
  `src/` 함수는 일반 Python 값만 받는다.
- 추론 결과를 먼저 파일로 쓴다. 전체 평가와 슬라이스 평가, 정성 분석, 모델 비교는 그 파일을 읽는다.
  모델을 다시 돌리지 않고 분석을 반복한다.
- `infer` 패키지는 학습·평가·API 모듈을 불러오지 않는다.
- [workflows.detection](../../../../src/workflows/detection.py)이 추론 실행을 맡는다.
  실행 폴더 확보, 출처 기록, 모델 적재, 추론, 지연 측정 순서다.
  평가할 때는 같은 추론 함수를 `eval.pipeline`에 넘긴다.
  [eval.pipeline](../../../../src/eval/pipeline.py)이 평가 순서를 제어한다.
  [tracking.session](../../../../src/tracking/session.py)은 실행 상태와 로그를 관리한다.
  전체 지표 계산, 슬라이스 평가와 정성 사례 선별은 같은 라벨과 예측을 쓴다.
  `tracking.eval.record_mlflow`가 평가 결과를 기록하고 `run.json`에 Run ID를 저장한다.
- 새 라이브러리를 들이지 않는다. `lab` 이미지에 있는 것을 쓴다(5.7절).

## 2. 모듈

`data`, `train`, `infer`, `eval`은 `src/`와 `scripts/`에서 같은 이름을 쓴다.
이전 이름은 `evaluation` → `eval`, `inference` → `infer`, `training` → `train`이다.
이전 날짜의 문서와 ADR은 이전 이름을 그대로 쓴다.

| 모듈 | 책임 | 입력 | 출력 | TASK |
|---|---|---|---|---|
| [data.registry](../../../../src/data/registry.py) | 이름·별칭·UID·릴리스 키를 대조한다 | 등록 목록과 참조 | 실제 폴더와 등록 정보 | 공용 |
| [data.execution](../../../../src/data/execution.py) | Hydra 경로를 확인하고 평가 입력을 기록한다 | 선택한 분할, 클래스 대응과 표본 범위 | `dataset_inputs.evaluation` | 공용 |
| [data.fingerprint](../../../../src/data/fingerprint.py) | 이미지·정답·분할과 실제 입력을 대조한다 | 전체 분할 또는 선택한 ID | 전체·분할·입력별 지문 | 공용 |
| `data.dataset_input` | COCO와 선택적 `manifest.csv` 읽기, 이미지 루트 해석, 해시 계산과 이미지별 라벨 묶기 | 데이터셋 폴더, 분할 목록 | 메타데이터, COCO 문서, 파일 해시 | 공용 |
| `data.dataset_output` | 임시 폴더 준비와 결과 폴더 교체 | 결과 경로, 저장할 파일 | 결과 폴더 | 공용 |
| `data.validate` | 매핑, 상자 범위, class, 손상 파일, 분포, 중복·누출 검사. GT 그리기 | 데이터셋 폴더 | 검증 결과 폴더(5.5절) | 01 |
| `data.metadata` | 이미지·객체 메타데이터 추출, 검사, 저장 | `manifest.csv`, COCO JSON, 101 원본 `meta` | [metadata-schema](../data/metadata-schema.md)의 파일 | 05 |
| `infer.schema` | 추론 결과 형식. 쓰기와 읽기. 추론 조건 변환 | 추론 설정 | `Detection`, `ImagePrediction`, 추론 조건 4개 | 03 |
| `infer.models` | 레지스트리 항목으로 모델 로딩. class 대응. 가중치 해시 확인 | `ModelSpec` | `Detector` | 03 |
| `infer.pipeline` | 이미지 목록 배치 추론, 좌표 변환, 지연 측정, JSON 배열 쓰기 | `Detector`, 이미지 목록, 추론 설정 | `predictions.json`, `profiling/latency.json` | 03 |
| `eval.schema` | 평가 CSV의 열과 순서 정의 | 공통 지표 이름 | 이미지별 결과, 곡선, 슬라이스의 열 목록 | 공용 |
| `eval.metrics` | COCO AP, 짝짓기, 고정 기준값 지표, 스윕, 곡선, 배경 이미지 오검출 | `predictions.json`, COCO JSON | `metrics.json`, `per_image.csv`, `matches.jsonl`, `artifacts/curves/*.csv` | 04 |
| [eval.plots](../../../../src/eval/plots.py) | PR, F1-신뢰도, IoU 스윕 곡선 그리기. `matplotlib`은 이 모듈만 쓴다 | 곡선 표 | `artifacts/figures/`의 PNG | 04 |
| `eval.slices` | 메타데이터 값별 지표 | 짝짓기 결과, 메타데이터 | `slices.csv` | 06 |
| `eval.qualitative` | 단일 평가의 검수 사례 선별 | 짝짓기 결과, 메타데이터 | `qualitative/cases.csv` | 07 |
| [eval.registry](../../../../src/eval/registry.py) | 모델 레지스트리와 학습 기록 읽기 | `configs/eval/models.yaml`, 학습 `run.json` | `ModelSpec`, 모델 출처 | 02 |
| [eval.inputs](../../../../src/eval/inputs.py) | 라벨과 예측 읽기, 해시와 이미지별 대응 검사 | 평가 폴더와 데이터셋 | 평가 입력과 이미지별 예측 | 04 |
| [eval.comparison](../../../../src/eval/comparison.py) | 완료 상태와 평가 조건 검사, 지표 차이와 사례 비교 | 평가 결과 두 건 | 비교 폴더 | 02, 06, 07 |
| `tracking.eval` | 평가 Run의 MLflow 기록. tag, Description, 학습 Run 연결 | 평가 결과, Run 정보 | MLflow Run | 08 |
| `workflows.detection` | 단독 추론 실행. 평가에 같은 추론 함수를 넘긴다 | 설정 사전, 프로젝트 경로 | 추론 실행 폴더 | 02~08 |
| `eval.pipeline` | 평가 순서 제어와 평가 모듈 호출. 예측이 없으면 넘겨받은 추론 함수를 부른다 | Hydra에서 푼 설정 값 | 평가 실행 폴더 | 02~08 |
| `tracking.common` | MLflow 연결, 공통 태그, 데이터셋과 모델 등록 | 실행 설정과 출처 | MLflow 실험과 등록 정보 | 08 |
| `tracking.schema` | 실행 이름, 태그 값, 모델 별칭과 공통 지표 이름 정의 | 기록 규격 | 계산·비교·기록에 쓰는 지표 목록 | 공용 |
| `tracking.rundir` | 실행 폴더 확보와 잠금, 파일 입출력 | 실행 경로와 기록 | `run.json` | 공용 |
| `tracking.session` | 실행 기록 생성, 시작·종료 상태 저장, 실행 로그 관리 | 실행 경로, 모델 정보와 출처 | `run.json`, `log.txt` | 공용 |
| `tracking.provenance` | 코드와 데이터의 출처 수집 | 저장소와 데이터셋 경로 | 버전과 해시 | 공용 |
| `tracking.config_diff` | 기준 실행과의 설정 차이 계산 | 두 실행의 설정 | `config_diff.json`과 태그 | 공용 |
| `utils.file_io` | 파일 SHA-256 계산, JSON·JSONL·CSV·YAML 읽기와 쓰기 | 경로, 값 | 해시, 값, 파일 | 공용 |
| `utils.boxes` | 상자 좌표 변환, IoU 계산 | 상자 좌표, 이미지 크기 | COCO 상자, IoU 행렬 | 공용 |
| `utils.visualizer` | 상자 그리기, 이미지 붙이기와 저장. 지금은 `src`에서 쓰는 곳이 없다 | 이미지, 상자 목록 | 이미지 | 공용 |
| `utils.logger` | 로그 파일 핸들러 연결과 해제 | 로그 경로, 제외할 로거 이름 | 파일 핸들러 | 공용 |

### 2.1 실행 스크립트

| 스크립트 | 설정 | 부르는 모듈 |
|---|---|---|
| `scripts/data/validate_dataset.py` | `configs/prep/validate_dataset.yaml` | `data.validate` |
| `scripts/data/build_metadata.py` | `configs/prep/build_metadata.yaml` | `data.metadata` |
| `scripts/infer/run_inference.py` | `configs/infer/inference.yaml` | `workflows.detection.run_inference_job` |
| `scripts/eval/evaluate.py` | `configs/eval/evaluate.yaml` | `workflows.detection.run_evaluation_job` |
| `scripts/eval/compare_models.py` | `configs/eval/compare.yaml` | `eval.comparison.compare_runs` |
| `scripts/export/export_model.py` | `configs/export/export.yaml` | `workflows.export.run_export` |

- 데이터 스크립트는 기존 전처리 스크립트처럼 `configs/prep/`을 쓴다.
- 설정은 `configs/common.yaml`을 공유한다. `configs/infer/`, `configs/eval/`은 학습 설정처럼 defaults에 `/../common@_here_`를 쓴다. 링크를 만들지 않는다(`5a6283a`).
- 단독 추론과 평가는 [detection.yaml](../../../../configs/detection.yaml)을 함께 읽는다.
  모델, 데이터셋, 추론과 지연 측정의 기본값을 여기서 정한다.
  두 실행의 기본 결과 루트도 이 파일에서 읽는다. 고정 기준과 스윕은 `configs/eval/evaluate.yaml`에 둔다.
- `pyproject.toml`의 wheel 대상에 `src/infer`, `src/eval`, `src/tracking`, `src/workflows`가 포함된다.

### 추론용 모델 내보내기

[내보내기 명령](../../../../README.md#추론용-모델-내보내기)은 완료된 학습 실행의 체크포인트 한 개를 읽는다.
[모델 선택](../../../../src/workflows/export.py)은 로컬 모델 ID 또는 MLflow 버전·별칭을 받는다.
MLflow에서 조회한 경우 버전과 가중치 경로, 전체 SHA-256이 로컬 모델과 일치해야 한다.
DVC 포인터가 있으면 모델 ID, 원본 학습 UUID, 해시, 학습 데이터셋, 에폭과 배치를 대조한다.

파일명은 `<학습 데이터셋>_finetuned[_<변형>]_<모델과 크기>_<학습량>[_bs<배치>].pt` 형식이다.
실제 `global_step`이 있으면 `<값>step`, 없으면 0부터 센 `epoch`에 1을 더해 `<값>ep`로 적는다.
검증에 사용하는 v2 데이터셋과 학습한 데이터셋을 구분한다.
예를 들어 YOLOX-S가 첫 50에폭 중 최고점을 기록한 시점은 40에폭이다.

[추론용 파일 변환](../../../../src/infer/export.py)은 다음 순서로 실행한다.

1. `model`의 파라미터와 버전, 모델 계열, 크기, 클래스, 입력 해상도 및 패딩 정보를 보존한다.
   옵티마이저, 학습 설정, 중복 EMA, 난수 상태와 학습용 파라미터 사본을 제외한다.
2. 임시 파일을 다시 읽고 메타데이터, 텐서 이름, 자료형과 값을 대조한다.
3. 같은 이미지에 원본과 내보낸 모델을 적용한다. 검증 조건은 배치 1, conf 0.25, IoU 0.60, max_det 300이다.
   기본 검증 이미지는 혼합 v2 val의 정답이 가장 많은 장면, 목록 중간 장면, 정답이 가장 적은 장면이다.
   동일한 경로는 한 번만 사용한다. 검출 수와 클래스는 같아야 한다.
   점수의 절대 오차는 0.00001, 상자 좌표의 절대 오차는 0.0001픽셀까지 허용한다.
4. 원본의 해시를 다시 확인한다. 검증을 통과하면 같은 파일시스템에서 대상 이름을 한 번만 생성한다.
   중간에 실패하거나 같은 이름의 파일이 있으면 기존 파일을 유지한다.

이 검사는 파일 변환에 따른 차이를 확인한다. 전체 검증셋 평가와 Jetson의 성능 측정은 별도 작업이다.

## 3. 의존 관계

2026-12-12 코드 기준이다.

```mermaid
flowchart LR
    subgraph S[scripts/]
      VD[data/validate_dataset]
      BM[data/build_metadata]
      RI[infer/run_inference]
      EV[eval/evaluate]
      CM[eval/compare_models]
    end
    subgraph W[workflows/]
      WD[detection]
    end
    subgraph D[data/]
      DI[dataset_input]
      DO[dataset_output]
      DV[validate]
      DM[metadata]
      DC[child_zone]
    end
    subgraph I[infer/]
      IS[schema]
      IM[models]
      IP[pipeline]
    end
    subgraph E[eval/]
      EK[schema]
      ESS[pipeline]
      EM[metrics]
      ES[slices]
      EQ[qualitative]
      ER[registry]
      EI[inputs]
      EC[comparison]
      EP[plots]
    end
    subgraph T[tracking/]
      ET[eval]
      SS[session]
      RD[rundir]
      PV[provenance]
      TC[common]
      TS[schema]
      CD[config_diff]
    end
    subgraph UT[utils/]
      U[file_io]
      B[boxes]
      RL[logger]
    end
    VD --> DV
    BM --> DM
    RI & EV --> WD
    WD --> ESS & IM & IP & IS & ER & DI
    WD --> RD & PV & TS & SS
    CM --> EC
    EC --> ES & EQ & EI & DI & RD
    ESS --> EM & ES & EQ & ET & EI & IS
    EM --> EI & EP
    EP --> PL[(matplotlib)]
    ESS --> DM & DI
    ESS --> RD & PV & TC & SS
    ER & PV & ET --> RD
    SS --> RD & RL & PV & TS
    IP --> IM & IS
    IM & EM --> B
    IM --> IS
    IM --> LY[(libreyolo)]
    EM & ES & EQ & ER & EI --> IS
    EM & ES --> EK
    EM & ER & EC & EK & ET & TC --> TS
    EM & EQ --> DI
    EM --> DM
    ES --> EM
    DV --> DM
    DV & DM --> DC & DI & DO
    ET --> TC
    TC --> CD
    ET & TC --> MF[(mlflow)]
    EM --> CE[(faster_coco_eval)]
    DI & DO & DV & DM & ER & EI & EC & EM & ES & EQ & ESS & WD -.-> U
    IM & IS & IP & PV & RD & TC & CD -.-> U
```

공용 함수를 `utils`에 둘 때 세 기준을 쓴다.

1. 여러 패키지가 쓰는 순수 함수를 우선한다.
2. 의존 방향은 상위 패키지에서 `utils`로 향한다.
3. 도메인 규칙이 생기면 해당 패키지로 옮긴다.

- `infer`가 import하는 프로젝트 패키지는 `utils`뿐이다. 외부는 `libreyolo`, `torch`, 이미지 라이브러리만 쓴다.
- `eval`은 `infer.schema`로 예측 형식을 읽는다.
- `workflows.detection`은 추론할 때만 `infer.models`와 `infer.pipeline`을 불러온다.
  `run_dir`을 지정하면 기존 예측을 읽는다.
- `eval`은 `data`, `infer.schema`, `tracking`과 `utils`를 사용한다.
- 학습과 평가는 각각 `tracking.train`과 `tracking.eval`에 기록을 맡긴다.
  두 모듈은 `tracking.common`을 공유한다.
  평가 시 LibreYOLO 학습 로거를 불러오지 않는다.
- `tracking`에서 사용하는 다른 프로젝트 패키지는 `utils`뿐이다.
- `tracking`과 `eval`은 `torch`를 불러오지 않는다.
  패키지 버전은 `importlib.metadata`로 읽는다.
- `data`가 import하는 다른 프로젝트 패키지는 `utils`뿐이다.
- 추론 패키지에서 `libreyolo`는 `infer.models`만 불러온다.

한 곳에만 정의하는 것:

| 대상 | 정의 위치 | 쓰는 곳 |
|---|---|---|
| 파일 SHA-256 | `utils.file_io.sha256_file` | `data`, `infer`, `eval.inputs`, `tracking.provenance.file_sha256`(파일이 없으면 `None`), `tracking.provenance.short_sha256`(기록용 앞 12자리) |
| JSON·JSONL·CSV·YAML 읽기와 쓰기 | `utils.file_io` | `data`, `infer`, `eval`, `train`, `tracking` |
| 상자 좌표 변환과 IoU 계산 | `utils.boxes` | `infer.models`, `eval.metrics` |
| 실행 로그 연결과 해제 | `tracking.session.execution_log`와 `utils.logger` | `train.pipeline`, `workflows.detection`, `eval.pipeline` |
| 이미지 루트 해석 | `data.dataset_input.resolve_image_root` | `data.validate`, `workflows.detection`, `eval.pipeline`, `eval.comparison` |
| 추론 조건 `imgsz`·`conf`·`iou`·`max_det` | `infer.schema.prediction_options` | `workflows.detection`, `eval.pipeline` |
| 크기 구간 `small`·`medium`·`large`와 경계 | `data.metadata.size_bucket`, `SMALL_AREA_MAX`, `MEDIUM_AREA_MAX` | `data.validate`, `eval.metrics` |
| 촬영 묶음 `YYYY_MM_DD_HH_MM` | `data.child_zone.capture_group` (`strict=False`면 형식이 달라도 영상 이름을 돌려준다) | `data.build_coco`, `data.split_locations`, `data.validate`, `data.metadata` |
| 메타데이터 `build.json` 해시 검사 | `data.metadata.verify_metadata_inputs` | `eval.pipeline` |
| 이미지별 정답 묶기 | `data.dataset_input.annotations_by_image` | `data.metadata`, `eval.metrics`, `eval.qualitative` |
| 검출 건수와 정밀도·재현율·F1 집계 | `eval.metrics.detection_summary` | 고정 기준값 평가, 스윕, 슬라이스 평가 |
| 기준 실행과의 설정 차이 저장 | `tracking.common.record_config_diff` | `tracking.train`, `eval.pipeline` |
| 실험 분류와 출처 태그 | `tracking.common.extended_tags`, `tracking.common.source_tags` | `tracking.train`, `tracking.eval` |
| CUDA 동기화 | `infer.models.sync_if_cuda` | `infer.models`, `infer.pipeline` |

> [!warning] 패키지 이름 가림
> `lab`에서 `/app/src`는 `sys.path`의 site-packages 뒤에 있다.
> 같은 이름(`utils`, `data` 등)의 최상위 패키지가 설치되면 프로젝트 패키지가 가려진다.
> 의존성을 더하면 `importlib.util.find_spec("utils")`의 위치가 `/app/src/utils`인지 확인한다.
> 스크립트를 파일 경로로 실행하면 스크립트 폴더가 `sys.path` 맨 앞에 들어간다.
> 그래서 `scripts/` 아래 파일 이름을 `src/` 패키지 이름(`data`, `eval`, `infer`, `train`, `utils`, `workflows`)과 같게 짓지 않는다.
> 예: `scripts/training/train.py`는 `train` 패키지를 가려서 `run_training.py`로 바꿨다(2026-12-11).

> [!note] 데이터 검증의 추론 의존 해소 (2026-12-11)
> 검증·추론·평가는 상자를 그리지 않는다. 사례는 CSV와 `metrics.json`에 남기고 FiftyOne 검수 App에서 본다.

## 4. 데이터 흐름

```mermaid
flowchart TD
    DS[(data/processed/raw/multisource-person-long640-filtered-s2-v1/)] --> VAL[validate_dataset] --> VO[outputs/fiftyone/audit/val/데이터셋/]
    DS --> MB[build_metadata] --> MD[(data/processed/raw/metadata/데이터셋/)]
    RAW[(data/raw/ 101 원본 meta)] -.보강.-> MB
    REG[configs/eval/models.yaml] --> RI[run_inference]
    W[(프로젝트 루트의 weights/ 또는 학습 실행의 weights/)] --> RI
    DS --> RI
    RI --> P[outputs/workspace/detect/실행시각/predictions.json]
    P -. run_dir 지정 .-> EV[evaluate]
    DS --> EV
    REG --> EV
    W --> EV
    MD --> EV
    EV --> R[평가 실행 폴더의 예측, 지표, 슬라이스, 사례]
    EV --> ML[(MLflow 실험명과 실행명)]
    R --> CMP[compare_models] --> C[outputs/workspace/detect/비교시각/]
```

- 평가 실행 1건은 가중치 1개와 분할 1개를 다룬다.
- `run_dir=null`이면 평가 스크립트가 추론부터 시작한다.
  추론은 `workflows.detection.run_inference_job`이 맡는다. 단독 추론과 같은 함수다.
  기본 결과 경로는 `outputs/workspace/detect/<timestamp>/`이다.
- `run_dir`을 지정하면 기존 예측을 읽어 새 `eval` 실행에 결과를 저장한다.
- 기존 3분할의 test 평가 Run은 `test.json`으로 추론한다. `test-101`, `test-110` 지표는 같은 Run 안에서 함께 계산한다.
- 단독 추론은 별도 MLflow Run을 연다. 평가 내부 추론은 평가와 같은 Run을 쓴다.
  기존 예측을 쓰면 [원본 실행 링크](../tracking/mlflow-tracking-spec.md#실행-로그와-연관-실행)를 표시한다.
  `tracking.kind=none`이면 로컬에만 기록한다.
- 새 평가와 예측 재사용은 같은 [실험명 규칙](../tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)을 적용한다.
  기본 평가는 `eval_<데이터셋 약칭>`, 비교는 `compare_<데이터셋 약칭>`에 기록한다.

### 기존 예측 재사용

재집계할 때는 `run_dir`에 완료된 `infer` 또는 `eval` 폴더를 지정한다.
아래 예시는 혼합 v2에서 만든 전체 분할 예측을 로컬에서 다시 평가한다.
`RUN_DIR`에는 프로젝트 루트 기준의 상대 경로를 넣는다.
예를 들어 `outputs/workspace/detect/` 아래에서 원본 실행 폴더를 찾는다.
아래 명령은 경로를 지정하지 않으면 중단한다.

```bash
docker compose run --rm lab python scripts/eval/evaluate.py \
  run_dir="${RUN_DIR:?기존 추론 또는 평가 폴더를 지정하세요}" dataset=multisource-person-long640-filtered-s2-v1 tracking.kind=none
```

| 구분 | 적용 기준 |
|---|---|
| 원본에서 유지 | 모델 ID, 가중치 출처, 클래스 대응, 분할, 원래 추론 조건, 예측과 해시 |
| 새로 지정 | `eval.conf_fixed`, `eval.iou_match`, 스윕, 메타데이터 경로, 사례 선별 조건과 추적 설정 |
| 데이터 선택 | `dataset`으로 원본과 같은 데이터셋을 지정한다. 대상 분할은 원본 기록에서 읽는다 |
| 지연 시간 | 원본에 `profiling/latency.json`이 있으면 복사한다. 재집계 중에는 측정하지 않는다 |
| 실행 출처 | 새 UUID와 실행 시각을 부여한다. `source_prediction_run_id`는 예측을 가져온 실행의 로컬 UUID다 |

[재사용 코드](../../../../src/eval/pipeline.py#L76)는 라벨 경로와 해시, 예측 해시를 먼저 확인한다.
일부 이미지만 추론한 결과는 [전체 분할 검사](../../../../src/eval/inputs.py#L29)를 통과할 수 없다.
새 `.hydra/config.yaml`에는 재집계 요청값이 남는다.
실제 모델과 추론값은 `run.json`의 `model_id`와 `inference`에서 읽는다.
Git과 라이브러리 버전은 재집계 시점에 기록한다.
추론 당시 환경은 원본 실행까지 거슬러 확인한다.

모델, 분할, 입력 크기, 추론 IoU 또는 수집 하한을 바꾸려면 `run_dir=null`로 다시 추론한다.
재집계로는 수집 하한 아래의 예측이나 NMS에서 제거된 상자를 복원할 수 없다.
동일 조건 재현은 [회귀 확인](evaluation-protocol.md#101-회귀-확인)을 따른다.

## 5. 파일 형식

### 5.1 모델 레지스트리 `configs/eval/models.yaml`

```yaml
current_best: null            # 비교 결과 검증 뒤 사용자가 모델 ID 1개를 정한다
models:
  yolo9_p2-s.04c4875f.best:
    model: yolo9_p2-s
    role: finetuned
    weights: outputs/workspace/detect/2026-12-08-21-29-38-000000/weights/best-epoch-0050.pt
    weights_sha256: <앞 12자리>
    class_map: {0: 1}
    train_run_dir: outputs/workspace/detect/2026-12-08-21-29-38-000000
    initial_baseline: null  # P2 전용 사전 학습 가중치 없음
```

- 9개 항목의 목록: [evaluation-protocol 3절](evaluation-protocol.md#3-평가-대상)
- 로딩할 때 가중치 SHA-256이 다르면 멈춘다. 가중치가 바뀌었다는 뜻이다.
- `initial_baseline` 역할 항목은 고치지 않는다.
- 학습 Run의 MLflow ID는 `train_run_dir`의 `run.json`의 `mlflow.run_id`에서 읽는다.

### 5.2 추론 결과 `predictions.json`

JSON 배열의 원소 하나가 이미지 한 장에 해당한다. 한 줄에 원소 하나를 쓴다.
검출 결과가 없으면 `detections`에 빈 배열을 쓴다.
전체 평가에서 `inference.limit`으로 이미지가 제외되면 모델을 불러오기 전에 중단한다.
예측을 재사용하려면 원본 `run.json`의 `predictions_sha256`이 파일과 일치해야 한다.
`eval.inputs.index_predictions`가 분할의 이미지 ID와 예측 행을 대조한다.
행 누락, 중복, 분할 밖 ID, 파일명이나 모델 ID 불일치가 있으면 계산을 중단한다.
[eval.metrics](../../../../src/eval/metrics.py)는 전체 평가의 고정 지표, PR 곡선과 스윕에 같은 이미지별 입력을 쓴다.
새 평가 실행에 종료 시각과 판정 파일 해시를 기록한다. 원본 실행은 유지한다.

```json
{"schema_version": 1,
 "image_id": 17, "file_name": "101.교통.../20201014_015958_S_1089.jpg",
 "width": 640, "height": 360,
 "model_id": "yolo9_p2-s.04c4875f.best",
 "detections": [{"category_id": 1, "bbox": [296.63, 117.86, 5.66, 16.79], "score": 0.2917}],
 "batch_size": 16, "latency_ms": 3.12}
```

| 필드 | 뜻 |
|---|---|
| `image_id` | 그 분할 COCO 파일의 이미지 `id` |
| `file_name` | COCO `file_name`. 이미지 루트 기준 상대 경로 |
| `width`, `height` | 추론한 이미지 파일의 크기(px) |
| `model_id` | 레지스트리의 모델 ID |
| `detections[].category_id` | `class_map`을 적용한 평가 category. 지금은 항상 1 |
| `detections[].bbox` | COCO `[x_min, y_min, w, h]`. 추론한 이미지의 px 좌표. 소수 2자리 |
| `detections[].score` | 신뢰도. 소수 4자리 |
| `batch_size` | 이 이미지를 처리한 배치 크기 |
| `latency_ms` | 배치 모델 호출 시간 ÷ 배치 크기. 참고용이다 |

- 좌표 원점은 이미지 왼쪽 위다. x는 오른쪽, y는 아래로 커진다.
- 상자는 이미지 안으로 자른다. 자른 뒤 `w` 또는 `h`가 0 이하이면 버린다.
- 전처리(letterbox 등)와 좌표 복원은 LibreYOLO가 한다. 결과는 원본 이미지 좌표다(6절).
- `detections`는 `score` 내림차순이다.

### 5.3 평가 실행 폴더

`outputs/workspace/detect/<timestamp>/`에 학습·평가·추론 실행을 나란히 저장한다.
[실행명 규칙](../tracking/mlflow-tracking-spec.md#4-run-이름-규칙)에 따라 원자적으로 할당한다.
기본 평가는 모델을 한 번 추론한 뒤 같은 `eval` 실행에 지표를 저장한다.
기존 예측을 지정하면 원본을 보존하고 새 평가 기록에 `source_prediction_run_id`를 저장한다.

```text
├── .hydra/             config.yaml, overrides.yaml
├── run.json
├── log.txt
├── predictions.json
├── metrics.json
├── matches.jsonl
├── per_image.csv
├── slices.csv          메타데이터가 있을 때
├── artifacts/
│   ├── confusion_matrix.csv
│   ├── figures/          confusion_matrix.png, pr_curve.png, f1_conf_curve.png, iou_sweep.png
│   └── curves/           pr.csv, f1_conf.csv, iou_sweep.csv
├── qualitative/        사례를 선별할 때
└── profiling/          지연 측정 시 latency.json
```

| 실행 기록 | 내용 |
|---|---|
| `run_id`, `run_name` | 로컬 UUID와 실행 시각 |
| `kind`, `splits`, `status` | 실행 구분, 분할 목록, 현재 상태 |
| `source_model` | 모델 출처, 원본 학습 실행, 체크포인트, 스텝, SHA-256 |
| `dataset` | 데이터 이름, 경로, 버전, 라벨 파일 해시와 DVC 포인터 |
| `protocol`, `inference` | 평가 기준과 실제 추론 조건 |
| `mlflow` | 실험 ID, 실행 ID, 원본 학습의 MLflow 실행 ID |
| `fiftyone` | 평가 당시의 데이터셋 이름, 예측 필드, 평가 키. 현재 연결 상태는 [MLflow 태그](../tracking/mlflow-tracking-spec.md#fiftyone-연결-상태)에서 확인한다 |
| `created_at`, `finished_at` | 한국 시각 및 시차 |

`metrics.json`에서 평가 조건과 결과를 다음 순서로 확인한다.

| 키 | 내용 |
|---|---|
| `schema_version` | [평가 결과 형식](../../../../src/eval/metrics.py)의 버전. 현재 `1` |
| `conditions` | 데이터셋·분할과 두 해시, `imgsz`, `conf`, `iou`, `max_det`, `conf_fixed`, `iou_match`. 배치와 장비는 [별도로 확인한다](evaluation-protocol.md#10-비교-규칙) |
| `counts` | `images`·`negative_images`는 이미지 수(장), `gt_boxes`는 정답 상자 수(개). `predictions_raw`는 저장된 예측 수, `predictions_fixed`는 고정 신뢰도 기준을 통과한 예측 수다 |
| `coco` | `AP50-95`, `AP50`, `AP75`, `AP_small`, `AP_medium`, `AP_large`, `AR1`, `AR10`, `AR100`, `AR_small`, `AR_medium` |
| `fixed` | `conf`, `iou`, `tp`, `fp`, `fn`, `precision`, `recall`, `f1`, `recall_small`, `recall_medium` |
| `best_conf` | `conf`와 그 값의 `tp`, `fp`, `fn`, `precision`, `recall`, `f1`. `source`는 스윕으로 선택하면 `sweep_max_f1`, 검증값을 지정하면 `val_fixed`다 |
| `negatives` | 배경 이미지 수, FP가 있는 배경 이미지 수, 배경 이미지의 FP 수 |
| `subsets` | 기존 test에 출처별 라벨이 있을 때만 기록한다. `test-101`, `test-110`마다 `images`, `gt_boxes`, `coco`, `fixed`, `negatives`를 확인한다 |

`matches.jsonl` 1행:

```json
{"file_name": "...", "image_id": 17,
 "predictions": [{"index": 0, "score": 0.83, "result": "tp", "iou": 0.71, "ann_id": 52}],
 "missed": [{"ann_id": 53, "best_iou": 0.31}]}
```

- 고정 기준값(`conf` 0.25, IoU 0.50)의 결과다.
- `result`는 `tp` 또는 `fp`다. `missed`는 FN GT와 가장 가까운 예측의 IoU다.

`slices.csv`의 열:

| 열 | 내용 |
|---|---|
| `slice_key`, `slice_value` | 예: `weather`, `rainy`. 복합 조건은 `weather+time_of_day`, `rainy+dawn` |
| `images`, `gt` | 표본 수 |
| `tp`, `fp`, `fn`, `precision`, `recall`, `f1` | 고정 기준값 |
| `AP50`, `AP50-95` | 그 이미지만으로 COCO 평가 |
| `low_sample` | `images` < 50 또는 `gt` < 50이면 `true` (제안 값) |
| `missing_share` | [결측값이 포함된 행](quantitative-evaluation.md#4-환경별-성능을-측정한다)의 이미지 수를 전체 평가 이미지 수로 나눈 비율 |

- 기준 대비 변화(Δ)는 비교 폴더(5.6절)에 쓴다. `slices.csv`는 Run 1개의 값만 담는다.

`qualitative/cases.csv`의 열:

| 열 | 내용 |
|---|---|
| `case_type` | `fn_heavy`, `fp_heavy`, `negative_fp`, `low_iou_tp`, `low_conf_tp`, `tp_sample` |
| `file_name`, `image_id` | 이미지 |
| `reason` | 선별 근거 수치. 예: `fn=7`, `iou=0.52` |
| `image_path` | 호환용 빈칸. 원본은 `file_name`으로 찾는다 |
| `review_cause`, `review_note` | 선별 시 비워 둔다. 검토자는 [별도 표](qualitative-evaluation.md#검토용-표-만들기)에 원인과 메모를 쓴다 |

- 기본값으로 유형마다 최대 20장을 고른다. 같은 점수는 `file_name` 순이다. `tp_sample`은 seed 0으로 뽑는다.
- [eval.qualitative](../../../../src/eval/qualitative.py)의 `select_cases`가 사례를 고른다. 이 함수는 파일을 쓰지 않는다.
  `write_cases`가 `select_cases`를 호출하고 `cases.csv`를 쓴다.
- `review_cause` 값: `low_illumination`, `low_contrast`, `small_object`, `occlusion`, `motion_blur`, `background_confusion`, `annotation_error`, `localization_error`, `domain_shift`, `other`.
- 게시한 `cases.csv`는 MLflow 원본에 연결된다. 직접 편집하지 않는다.

### 5.4 지연 측정 `latency.json`

```json
{"device": "NVIDIA GeForce RTX 5070 Ti", "batch": 1, "warmup": 20, "images": 200,
 "annotation_split": "val", "sample_sha256": "<SHA-256 64자리>",
 "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "gpu_busy_before": false}
```

- 측정 조건: [evaluation-protocol 9절](evaluation-protocol.md#9-지연-시간)
- [측정 코드](../../../../src/infer/pipeline.py)는 분할 파일명에서 확장자를 뺀 값을 `annotation_split`에 쓴다.
- `sample_sha256`은 측정 순서대로 나열한 `[이미지 ID, 파일명]` 목록의 해시다.
  공백 없이 JSON으로 직렬화한다. 비ASCII 문자는 이스케이프한다.
  이미지 파일의 내용은 해시에 포함하지 않는다.
- [비교 코드](../../../../src/eval/comparison.py)는 장치명, 배치, 준비 횟수, 실제 장수, 분할, 표본 해시를 비교한다.
  측정 결과가 없거나 조건이 빠진 이전 실행도 지연 비교에서 제외한다.
  제외 시 `metrics.json`에 `latency` 대신 `latency_skip_reason`을 쓴다.
- `gpu_busy_before`는 측정 직전에 다른 프로세스가 GPU를 쓰고 있었는지다.

### 5.5 데이터 검증 폴더

[검증 설정](../../../../configs/prep/validate_dataset.yaml)은 `outputs/fiftyone/audit/val/<dataset>/`에 쓴다.
학습셋 검수표는 `outputs/fiftyone/audit/train/<dataset>/`에 둔다.
모델 실행은 [실행명 규칙](../tracking/mlflow-tracking-spec.md#4-run-이름-규칙)에 따라 시각별로 기록한다.

```text
outputs/fiftyone/audit/val/multisource-person-long640-filtered-s2-v1/
├── report.json     검사 항목별 결과, 수치, 생성 시각, 입력 해시
├── issues.csv      문제 행. 열: check, split, file_name, ann_id, detail
└── stats/          분할별 분포 CSV (양성/배경, 이미지당 객체 수, 크기)
```

- 이전 검증 기록은 `outputs/fiftyone/audit/val/detect-person-all-640-2split-v2/`에 남아 있다.
- 별도 누출 검사 기록인 `leakage-check.json`은 [v2 검사 결과](../../records/experiments/baseline-evaluation-report.md#제외-기준과-한계)에서 확인한다.
- 이미 있으면 멈춘다. `overwrite=true`면 이번에 생성한 파일만 교체하고, 같은 폴더의 검수 기록은 남긴다.
- 데이터셋 파일은 읽기만 한다. 문제를 찾아도 고치지 않는다.
- 분할 간 누출 검사: 같은 `file_name`, 같은 장소·카메라(101), 같은 촬영 묶음(110)이 두 분할에 있는지 본다.
- 중복 검사: 같은 파일 내용(해시)이 다른 `file_name`으로 있는지 본다.
- 검사 순서가 `issues.csv`의 행 순서다. [data.validate](../../../../src/data/validate.py)는 단계마다 함수 1개를 쓴다.

| 순서 | 함수 | 검사 | 요구사항 |
|---:|---|---|---|
| 1 | `_check_annotations` | 이미지 ID·파일명 중복, category, 상자 범위. 분할별 분포 집계 | DV-2, DV-3, DV-5 |
| 2 | `_check_manifest` | `manifest.csv`와 COCO의 1:1 대응, 이미지별 사람 수 | DV-4 |
| 3 | `_record_leaks` | 파일명, 장소, 카메라, 촬영 묶음의 분할 간 누출 | DV-6 |
| 4 | `_check_image_files` | 파일 존재, 디코딩, 크기 | DV-1 |
| 5 | `_record_duplicate_content` | 내용이 같은 파일 묶음 | DV-7 |
| 6 | `_write_tables` | `issues.csv`와 `stats/` 저장 | DV-8 |

### 5.6 비교 폴더

[비교 명령](../../../../scripts/eval/compare_models.py)은 [설정](../../../../configs/eval/compare.yaml)의 `run_a`, `run_b`로 완료된 평가 실행을 받는다.
[공통 절차](../../../../src/eval/comparison.py)가 출처를 대조한 뒤 [검출 비교](../../../../src/eval/detection_comparison.py)가 이미지별 판정과 변화량을 계산한다.
모델을 다시 로드하거나 추론하지 않는다. 체크포인트 파일은 SHA-256 검증에 사용한다.

```text
outputs/workspace/detect/<timestamp>/
├── .hydra/             config.yaml, overrides.yaml
├── run.json            kind=compare, source_models.run_a, source_models.run_b
├── log.txt
├── metrics.json        전체 지표 A, B, B − A와 사례 분류별 건수
├── comparison.csv      전 이미지의 TP, FP, FN, F1과 정답 ID 변화
└── slices_delta.csv    양쪽에 같은 메타데이터 집계가 있을 때
```

`source_models`에는 각 모델의 학습 ID와 체크포인트, 평가 실행 UUID, MLflow ID, 예측·판정·지표 해시를 보존한다.
`experiments.csv`는 `eval_a`와 `eval_b`에 평가 실행의 UUID를 기록한다.
[MLflow 연동](../../../../src/tracking/eval.py)은 비교 지표로 `delta/coco/AP50-95` 등 차이를 기록한다.
[비교 Run](../tracking/mlflow-tracking-spec.md#8-비교-run)에서 두 원본 평가와 결과표를 연다.
[val 동기화](../../../../scripts/review/fiftyone/sync.py)는 실행 중인 Run을 건너뛴다.
MLflow에서 정상 종료한 실행의 [게시 목록](../../../../src/tracking/run_catalog.py)을 확인한다.
과거 실행은 [선택한 Run](../tracking/mlflow-tracking-spec.md#fiftyone-연결-상태)만 가져온다.
비교는 같은 검증본의 두 평가를 대조한 뒤 순위가 있는 방향의 뷰를 만든다.
비교만 선택하면 미선택 과거 평가의 예측 필드는 추가하지 않는다.
연결 후 [검수 화면](qualitative-evaluation.md#fiftyone-저장-뷰)에서 정량 지표를 확인한다.
[저장 뷰 이름](qualitative-evaluation.md#fiftyone-저장-뷰)은 두 모델과 체크포인트 뒤에 `improved` 또는 `degraded`를 붙인다.
원본 평가와 연결할 때 전체 UUID, 모델 ID와 예측·판정 파일 해시를 대조한다.

### 5.7 쓰는 라이브러리

`lab` 이미지에 이미 있다(2026-12-11 확인). 새로 설치하지 않는다.

| 쓰임 | 라이브러리 |
|---|---|
| COCO AP | `faster_coco_eval` 1.8.1 (LibreYOLO `fast-eval`과 같다) |
| 표 처리 | `pandas` 3.1.1 |
| 그림 | `matplotlib` 3.11.2, `opencv` 5.1.0, `Pillow` 13.0.0 |

## 6. LibreYOLO 연동 지점

2026-12-11에 `lab`(LibreYOLO 1.8.0)에서 확인했다.

| 지점 | 확인한 동작 | 우리 쪽 |
|---|---|---|
| 모델 생성 | `LibreYOLO(<가중치 경로>)`가 모델 계열 객체를 돌려준다. 예: `LibreYOLO9P2` | `infer.models` |
| 클래스 이름 | `model.names`. 사전 학습 4개는 COCO 80개 중 `person`만 남긴다. 학습 가중치 5개는 `person`만 있다 | `class_map`으로 클래스 번호 0을 범주 ID 1에 대응 |
| 기본 입력 크기 | `model.input_size`. `rfdetr-s` 사전 학습은 512, 나머지 640 | 항상 `imgsz=640`을 넘긴다 |
| 추론 호출 | `model(source, conf=0.25, iou=0.45, imgsz=None, classes=None, max_det=300, batch=1, ...)` | 평가 조건 값을 모두 명시한다 |
| 결과 | `Results` 목록. `boxes.xyxy`, `boxes.conf`, `boxes.cls`. `orig_shape`은 `(높이, 너비)` | `xyxy`를 COCO `xywh`로 바꾼다 |
| 좌표 | `boxes.xyxy`는 원본 이미지 px 좌표다 | 그대로 쓴다 |
| 주의 | `boxes.xywh`는 **중심** 좌표다(`cx, cy, w, h`). COCO `bbox`와 다르다 | `xywh`를 쓰지 않는다 |
| 속도 | `Results.speed`는 빈 dict다 | 지연 시간은 직접 잰다 |
| 검증 | `model.val(data, split=..., conf=0.001, iou=0.6, imgsz, batch, ...)` | 회귀 확인의 참고값. 평가는 자체 코드로 한다 |
| `LibreDFINE` `eval()` 누락 | `nc != 80` 학습 가중치 로딩 시 `_rebuild_for_new_classes`가 `model.eval()`을 호출하지 않아 `training=True`가 남는다 | `infer.models.load()`에서 내부 `torch.nn.Module`에 `eval()`을 강제한다 |

## 7. 테스트

| 종류 | 대상 | 데이터 |
|---|---|---|
| 단위 | 짝짓기, P/R/F1, 스윕, `best_conf`, 좌표 변환, class 대응, 메타데이터 규칙 | 작은 가짜 COCO |
| 지표 정확성 | 손으로 계산한 TP·FP·FN과 비교. COCO AP는 `faster_coco_eval` 결과와 비교 | 가짜 예측 |
| 스키마 | `predictions.json`, `metrics.json`, 메타데이터 CSV의 열과 값 | 가짜 출력 |
| 스모크 | 실제 가중치 1개로 val 이미지 몇 장 추론 | `detect-person-all-640` |
| 회귀 | 학습 val `AP50-95`가 학습 기록과 맞는지 | [evaluation-protocol 10.1절](evaluation-protocol.md#101-회귀-확인) |
| MLflow | 평가 Run의 tag·Description·지표가 규격대로 남는지 | 로컬 또는 임시 MLflow |

- 테스트 위치는 기존 규칙을 따른다. `tests/src/<패키지>/`, `tests/scripts/<과업>/`.
