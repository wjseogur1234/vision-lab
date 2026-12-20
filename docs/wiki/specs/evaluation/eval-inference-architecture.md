---
type: spec
version: "0.0.0-draft.34"
tags: [architecture, inference, evaluation, metadata]
phase: [2]
sources: ["wiki/specs/training/training-architecture.md", "wiki/specs/adr/adr-0002-scripts-by-output-stage.md", "wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/plans/phase_2/roadmap/phase2-plan.md", "wiki/specs/evaluation/evaluation-protocol.md", "wiki/specs/data/metadata-schema.md", "wiki/specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md", "wiki/records/experiments/baseline-evaluation-report.md", "wiki/GLOSSARY.md"]
created: 2026-12-11
updated: 2026-12-20
---

# Phase 2 추론·평가 구조 설계

데이터 검증, 메타데이터, 추론, 평가, 실험 기록의 코드 구조다.
모듈의 책임, 입력, 출력, 의존 관계를 정한다.
[추론과 짝짓기](../../GLOSSARY.md#추론과-짝짓기)의 용어를 따른다.
5절은 모듈 사이에 주고받는 파일 형식을 정의한다.

- 계획: [phase2-plan](../../plans/phase_2/roadmap/phase2-plan.md)
- 요구사항: [evaluation-spec](../../plans/phase_2/evaluation/evaluation-spec.md)
- 학습 쪽 구조: [training-architecture](../training/training-architecture.md)

> [!note] 구현 반영 완료 (2026-12-11)
> Phase 2 모듈과 스크립트 구현을 마쳤다.
> 파일 형식(5절)은 여러 모듈이 함께 읽으므로 바꾸기 전에 사용자에게 알린다.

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
| `data.dataset_input` | COCO와 선택적 `manifest.csv` 읽기, 이미지 루트 해석, 해시 계산과 이미지별 라벨 묶기 | 데이터셋 폴더, 분할 목록 | 메타데이터, COCO 문서, 파일 해시 | 공용 |
| `data.dataset_output` | 임시 폴더 준비와 결과 폴더 교체 | 결과 경로, 저장할 파일 | 결과 폴더 | 공용 |
| `data.validate` | 매핑, 상자 범위, class, 손상 파일, 분포, 중복·누출 검사. GT 그리기 | 데이터셋 폴더 | 검증 결과 폴더(5.5절) | 01 |
| `data.metadata` | 이미지·객체 메타데이터 추출, 검사, 저장 | `manifest.csv`, COCO JSON, 101 원본 `meta` | [metadata-schema](../data/metadata-schema.md)의 파일 | 05 |
| `infer.schema` | 추론 결과 형식. 쓰기와 읽기. 추론 조건 변환 | 추론 설정 | `Detection`, `ImagePrediction`, 추론 조건 4개 | 03 |
| `infer.models` | 레지스트리 항목으로 모델 로딩. class 대응. 가중치 해시 확인 | `ModelSpec` | `Detector` | 03 |
| `infer.pipeline` | 이미지 목록 배치 추론, 좌표 변환, 지연 측정, JSONL 쓰기 | `Detector`, 이미지 목록, 추론 설정 | `predictions.jsonl`, `latency.json` | 03 |
| `eval.schema` | 평가 CSV의 열과 순서 정의 | 공통 지표 이름 | 이미지별 결과, 곡선, 슬라이스의 열 목록 | 공용 |
| `eval.metrics` | COCO AP, 짝짓기, 고정 기준값 지표, 스윕, 곡선, 배경 이미지 오검출 | `predictions.jsonl`, COCO JSON | `metrics.json`, `per_image.csv`, `matches.jsonl`, `curves/*.csv` | 04 |
| [eval.plots](../../../../src/eval/plots.py) | PR, F1-신뢰도, IoU 스윕 곡선 그리기. `matplotlib`은 이 모듈만 쓴다 | 곡선 표 | `curves/*.png` | 04 |
| `eval.slices` | 메타데이터 값별 지표 | 짝짓기 결과, 메타데이터 | `slices.csv` | 06 |
| `eval.qualitative` | 사례 자동 선별, 그리기, 두 모델 나란히 그리기 | 짝짓기 결과, 메타데이터, 이미지 | `qualitative/`, 비교 폴더 | 07 |
| [eval.registry](../../../../src/eval/registry.py) | 모델 레지스트리와 학습 기록 읽기 | `configs/eval/models.yaml`, 학습 `run.json` | `ModelSpec`, 모델 출처 | 02 |
| [eval.inputs](../../../../src/eval/inputs.py) | 라벨과 예측 읽기, 해시와 이미지별 대응 검사 | 평가 폴더와 데이터셋 | 평가 입력과 이미지별 예측 | 04 |
| [eval.comparison](../../../../src/eval/comparison.py) | 완료 상태와 평가 조건 검사, 지표 차이와 사례 비교 | 평가 결과 두 건 | 비교 폴더 | 02, 06, 07 |
| `tracking.eval` | 평가 Run의 MLflow 기록. tag, Description, 학습 Run 연결 | 평가 결과, Run 정보 | MLflow Run | 08 |
| `workflows.detection` | 단독 추론 실행. 평가에 같은 추론 함수를 넘긴다 | 설정 사전, 프로젝트 경로 | 추론 실행 폴더 | 02~08 |
| `eval.pipeline` | 평가 순서 제어와 평가 모듈 호출. 예측이 없으면 넘겨받은 추론 함수를 부른다 | Hydra에서 푼 설정 값 | 평가 실행 폴더 | 02~08 |
| `tracking.common` | MLflow 연결, 공통 태그, 데이터셋과 모델 등록 | 실행 설정과 출처 | MLflow 실험과 등록 정보 | 08 |
| `tracking.schema` | 실행 이름, 태그 값, 모델 별칭과 공통 지표 이름 정의 | 기록 규격 | 계산·비교·기록에 쓰는 지표 목록 | 공용 |
| `tracking.rundir` | 실행 폴더 확보와 잠금, 파일 입출력 | 실행 경로와 기록 | `run.json` | 공용 |
| `tracking.session` | 실행 기록 생성, 시작·종료 상태 저장, 실행 로그 관리 | 실행 경로, 모델 정보와 출처 | `run.json`, `execution.log` | 공용 |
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

- 데이터 스크립트는 기존 전처리 스크립트처럼 `configs/prep/`을 쓴다.
- 설정은 `configs/common.yaml`을 공유한다. `configs/infer/`, `configs/eval/`은 학습 설정처럼 defaults에 `/../common@_here_`를 쓴다. 링크를 만들지 않는다(`5a6283a`).
- 단독 추론과 평가는 [detection.yaml](../../../../configs/detection.yaml)을 함께 읽는다.
  모델, 데이터셋, 추론과 지연 측정의 기본값을 여기서 정한다.
  출력 경로와 평가 기준은 각 실행 설정에 둔다.
- `pyproject.toml`의 wheel 대상에 `src/infer`, `src/eval`, `src/tracking`, `src/workflows`가 포함된다.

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
> 검증·추론·평가는 상자를 그리지 않는다. 사례는 CSV와 `comparison.json`에 남기고 FiftyOne 검수 App에서 본다.

## 4. 데이터 흐름

```mermaid
flowchart TD
    DS[(data/processed/detect-person-all-640-2split-v2/)] --> VAL[validate_dataset] --> VO[outputs/runs/detect/eval/data/데이터셋/]
    DS --> MB[build_metadata] --> MD[(data/processed/metadata/데이터셋/)]
    RAW[(data/raw/ 101 원본 meta)] -.보강.-> MB
    REG[configs/eval/models.yaml] --> RI[run_inference]
    W[(weights/baseline/v1/ 또는 outputs/runs/detect/train/)] --> RI
    DS --> RI
    RI --> P[outputs/runs/detect/eval/실행명/predictions.jsonl]
    P -. run_dir 지정 .-> EV[evaluate]
    DS --> EV
    REG --> EV
    W --> EV
    MD --> EV
    EV --> R[평가 실행 폴더의 예측, 지표, 슬라이스, 사례]
    EV --> ML[(MLflow person-detection/eval)]
    R --> CMP[compare_models] --> C[outputs/runs/detect/eval/compare/]
```

- 평가 실행 1건은 가중치 1개와 분할 1개를 다룬다.
- `run_dir=null`이면 평가 스크립트가 추론부터 시작한다.
  추론은 `workflows.detection.run_inference_job`이 맡는다. 단독 추론과 같은 함수다.
  기본 결과 경로는 `outputs/runs/detect/eval/<실행명>/`이다.
- `run_dir`을 지정하면 그 폴더의 예측을 읽는다. 평가 결과도 같은 폴더에 쓴다.
- 단독 추론과 평가는 같은 결과 루트에서 번호를 배정한다.
  `run_dir` 재사용 시 기존 라벨 경로와 `annotation_sha256`을 확인한다.
  불일치는 상태와 로그를 바꾸기 전에 거부한다.
- 기존 3분할의 test 평가 Run은 `test.json`으로 추론한다. `test-101`, `test-110` 지표는 같은 Run 안에서 함께 계산한다.
- MLflow Run은 `evaluate`가 연다. `run_inference`만 돌리면 MLflow 기록은 없다.

## 5. 파일 형식

### 5.1 모델 레지스트리 `configs/eval/models.yaml`

```yaml
current_best: null            # 모델 ID 1개. test 최종 비교 뒤 사용자가 정한다
models:
  yolo9_p2-s.run-003.best:
    model: yolo9_p2-s
    role: finetuned
    weights: outputs/runs/detect/train/run-003__yolo9_p2-s__architecture-p2_head__all640/weights/checkpoint/best_e50.pt
    weights_sha256: <앞 12자리>
    class_map: {0: 1}
    train_run_dir: outputs/runs/detect/train/run-003__yolo9_p2-s__architecture-p2_head__all640
    initial_baseline: null  # P2 전용 사전 학습 가중치 없음
```

- 9개 항목의 목록: [evaluation-protocol 3절](evaluation-protocol.md#3-평가-대상)
- 로딩할 때 가중치 SHA-256이 다르면 멈춘다. 가중치가 바뀌었다는 뜻이다.
- `initial_baseline` 역할 항목은 고치지 않는다.
- 학습 Run의 MLflow ID는 `train_run_dir`의 `run.json`(`mlflow_run_id`)에서 읽는다.

### 5.2 추론 결과 `predictions.jsonl`

이미지별 예측 1건을 한 줄에 쓴다.
검출 결과가 없으면 `detections`에 빈 배열을 쓴다.
전체 평가에서 `inference.limit`으로 이미지가 제외되면 모델을 불러오기 전에 중단한다.
예측을 재사용할 때는 `run.json`에 저장된 해시가 있으면 먼저 대조한다.
`eval.inputs.index_predictions`가 분할의 이미지 ID와 예측 행을 대조한다.
행 누락, 중복, 분할 밖 ID, 파일명이나 모델 ID 불일치가 있으면 계산을 중단한다.
[eval.metrics](../../../../src/eval/metrics.py)는 전체 평가의 고정 지표, PR 곡선과 스윕에 같은 이미지별 입력을 쓴다.
평가를 다시 시작하면 이전 종료 시각, 오류와 짝짓기·이미지별 결과 해시를 초기화한다.

```json
{"schema_version": 1,
 "image_id": 17, "file_name": "101.교통.../20201014_015958_S_1089.jpg",
 "width": 640, "height": 360,
 "model_id": "yolo9_p2-s.run-003.best",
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

새 평가를 시작할 때의 기본 경로 예시다.

```text
outputs/runs/detect/eval/run-027__yolo9-s-pre__all640-2split-v2__val__eval-init/
├── run.json             실행 정보와 상태
├── config.yaml          해석한 Hydra 설정
├── config_diff.json     기준 설정과의 차이 (비교할 설정이 있을 때)
├── <실행명>__execution.log  실행 로그
├── execution.log        같은 로그를 가리키는 상대 링크
├── predictions.jsonl    5.2절
├── latency.json         지연 측정 결과 (배치 1)
├── metrics.json         전체 지표
├── per_image.csv        이미지별 GT 수, 예측 수, TP, FP, FN (고정 기준값)
├── matches.jsonl        이미지별 짝짓기 결과
├── confusion_matrix.csv
├── curves/              pr.csv, f1_conf.csv, iou_sweep.csv, 그림 PNG
├── slices.csv           메타데이터가 있을 때
└── qualitative/         cases.csv
```

- 새 실행의 번호는 해당 결과 루트의 최대 번호 다음부터 시작한다.
- [실행명 규칙](../tracking/mlflow-tracking-spec.md#4-run-이름-규칙)에 따라 학습은 따로 매긴다. 단독 추론과 평가는 번호를 공유한다.
- 평가 `run-003`과 학습 `run-003`은 다른 실행이다. `run_dir` tag와 `experiment.type` tag로 구분한다.

`run.json`의 키:

| 키 | 내용 |
|---|---|
| `id` | 평가 Run UUID |
| `name` | `run-027__yolo9-s-pre__all640-2split-v2__val__eval-init` 같은 전체 실행 폴더 이름 |
| `type` | `evaluation` |
| `status` | `predicting`, `predicted`, `evaluating`, `completed`, `failed` |
| `model_id`, `model`, `role` | 레지스트리 값 |
| `weights`, `weights_sha256` | 가중치 경로와 해시 |
| `train_run_dir`, `train_mlflow_run_id` | 학습 Run. 사전 학습 모델은 `null` |
| `dataset`, `dataset_hash`, `split`, `split_hash`, `annotation_file`, `annotation_sha256` | 평가 데이터와 해당 분할 COCO SHA-256 앞 12자리 |
| `inference` | `imgsz`, `conf`, `iou`, `max_det`, `batch`, `device` |
| `git_commit`, `git_dirty` | 코드 상태 |
| `libreyolo_version`, `torch_version` | 추론 때 설치된 패키지 버전. 평가 Run의 `env.libreyolo`, `env.torch`가 된다. `torch_version`이 없는 기존 기록은 `unknown`으로 기록한다 |
| `mlflow_run_id` | `evaluate`가 연 Run. 그 전에는 `null` |
| `created`, `finished` | UTC 시각 |

`metrics.json`의 최상위 키:

| 키 | 내용 |
|---|---|
| `conditions` | [evaluation-protocol 5절](evaluation-protocol.md#5-고정-평가-조건)의 값. 비교 도구가 검사한다 |
| `counts` | 이미지 수, 배경 이미지 수, GT 수, 예측 수 |
| `coco` | `AP50-95`, `AP50`, `AP75`, `AP_small`, `AP_medium`, `AP_large`, `AR1`, `AR10`, `AR100`, `AR_small`, `AR_medium` |
| `fixed` | `conf`, `iou`, `tp`, `fp`, `fn`, `precision`, `recall`, `f1`, `recall_small`, `recall_medium` |
| `best_conf` | `conf`와 그 값의 `tp`, `fp`, `fn`, `precision`, `recall`, `f1` |
| `negatives` | 배경 이미지 수, FP가 있는 배경 이미지 수, 배경 이미지의 FP 수 |
| `subsets` | test Run만. `test-101`, `test-110`마다 `coco`, `fixed` |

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
| `missing_share` | `slice_value`가 `missing`·`unknown`인 행이면 그 비율 |

- 기준 대비 변화(Δ)는 비교 폴더(5.6절)에 쓴다. `slices.csv`는 Run 1개의 값만 담는다.

`qualitative/cases.csv`의 열:

| 열 | 내용 |
|---|---|
| `case_type` | `fn_heavy`, `fp_heavy`, `negative_fp`, `low_iou_tp`, `low_conf_tp`, `tp_sample` |
| `file_name`, `image_id` | 이미지 |
| `reason` | 선별 근거 수치. 예: `fn=7`, `iou=0.52` |
| `image_path` | 그린 이미지 경로 |
| `review_cause` | 사람이 검토한 실패 원인. 처음에는 비어 있다 |
| `review_note` | 검토 메모 |

- 유형마다 20장을 고른다. 같은 점수는 `file_name` 순이다. `tp_sample`은 seed 0으로 뽑는다.
- [eval.qualitative](../../../../src/eval/qualitative.py)의 `select_cases`가 사례를 고른다. 이 함수는 파일을 쓰지 않는다.
  `select_and_render_cases`가 고른 사례를 그리고 `cases.csv`를 쓴다.
- `review_cause` 값: `low_illumination`, `low_contrast`, `small_object`, `occlusion`, `motion_blur`, `background_confusion`, `annotation_error`, `localization_error`, `domain_shift`, `other`.
- 코드는 `review_cause`를 채우지 않는다. 수치만으로 원인을 정하지 않는다.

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
  제외 시 `comparison.json`에 `latency` 대신 `latency_skip_reason`을 쓴다.
- `gpu_busy_before`는 측정 직전에 다른 프로세스가 GPU를 쓰고 있었는지다.

### 5.5 데이터 검증 폴더

> [!warning] 모순
> [ADR-0011](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md#결정)은 `outputs/runs/detect/valid/<dataset>/`을 지정한다.
> [검증 설정](../../../../configs/prep/validate_dataset.yaml)은 `outputs/runs/detect/eval/data/<dataset>/`에 쓴다.
> 아래 예시는 검증 설정과 [평가 보고서](../../records/experiments/baseline-evaluation-report.md)의 경로를 따른다.

```text
outputs/runs/detect/eval/data/detect-person-all-640/
├── report.json     검사 항목별 결과, 수치, 생성 시각, 입력 해시
├── issues.csv      문제 행. 열: check, split, file_name, ann_id, detail
└── stats/          분할별 분포 CSV (양성/배경, 이미지당 객체 수, 크기)
```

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

```text
outputs/runs/detect/eval/compare/<A>__<B>/
├── comparison.json    두 Run의 조건 검사 결과, 지표와 Δ, 개선·저하 사례(`side_by_side` 키)
└── slices_delta.csv   슬라이스별 두 값과 Δ
```

- `A`는 기준 실행, `B`는 비교할 실행이다. 각각 번호를 포함한 전체 폴더 이름을 쓴다.
- 이전 비교 결과에는 `run-001__run-002/`처럼 번호만 있는 폴더도 있다.
- 두 Run의 `metrics.json` `conditions`가 다르거나 `experiment.status`가 `valid`가 아니면 멈춘다.
- 최종 평가에서는 `eval.override_best_conf`로 검증 분할에서 정한 기준값을 고정한다.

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
| 스키마 | `predictions.jsonl`, `metrics.json`, 메타데이터 CSV의 열과 값 | 가짜 출력 |
| 스모크 | 실제 가중치 1개로 val 이미지 몇 장 추론 | `detect-person-all-640` |
| 회귀 | 학습 val `AP50-95`가 학습 기록과 맞는지 | [evaluation-protocol 10.1절](evaluation-protocol.md#101-회귀-확인) |
| MLflow | 평가 Run의 tag·Description·지표가 규격대로 남는지 | 로컬 또는 임시 MLflow |

- 테스트 위치는 기존 규칙을 따른다. `tests/src/<패키지>/`, `tests/scripts/<과업>/`.
