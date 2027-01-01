---
type: spec
version: "0.16.3"
tags: [mlflow, fiftyone, outputs, logging, taxonomy, lineage, config-diff, dataset-tracking, model-registry, architecture]
phase: [1, 2]
sources:
  - ../src/tracking/layout.py
  - ../src/tracking/run_identity.py
  - ../src/tracking/run_archive.py
  - ../src/tracking/config_diff.py
created: 2026-12-11
updated: 2027-01-01
---

# 실험 분류 및 로그 계층 분리 설계

## 1. 실험 기록 읽기

실험은 작업과 데이터셋으로 묶는다. Run은 개별 실행이다.
같은 실험 안에서는 분류 태그로 목적과 변경점을 찾는다.

| 확인할 내용 | 이 문서에서 볼 곳 |
|---|---|
| 파일 경로와 웹 화면 | [저장 구조와 조회 예시](#7-outputs와-mlflow-fiftyone에서-실행-찾기) |
| 원본 학습과 가중치 | [실행 연결](#8-experiment-lineage-structure) |
| 기준 실행과 다른 설정 | [설정 차이](#9-configuration-diff-specification) |

## 2. Experiment Classification Taxonomy

모든 실험은 3개 직교 축으로 분류한다.

### 2.1 축 1: 연구 문제 (`research.problem`)

| 값 | 범위 | 비고 |
|---|---|---|
| `person-detection` | 보행자 객체 검출 (Phase 0~2) | 현재 활성 |
| `person-tracking` | 보행자 추적 (Phase 3 후보) | 향후 추가 |
| `person-segmentation` | 보행자 분할 (Phase 3 후보) | 향후 추가 |

### 2.2 축 2: 실행 성격 (`experiment.type`)

[실행 종류](../../../../src/tracking/layout.py)는 로컬 `run.json`의 `kind`로 구분한다.
MLflow의 `experiment.type`은 학습·평가 분류 태그다.

| `kind` | 실행 스크립트 | MLflow 기본 기록 | 역할 |
|---|---|---|---|
| `train` | `scripts/train/run_training.py` | `experiment.type=training` | 학습·재개 |
| `eval` | `scripts/eval/evaluate.py` | `experiment.type=evaluation` | 가중치 한 개의 추론과 평가 |
| `compare` | `scripts/eval/compare_models.py` | `kind=compare` | 두 평가 실행의 변화량 |
| `smoke` | `scripts/train/run_training.py experiment=smoke` | 없음 | 1에폭 동작 확인 |
| `infer` | `scripts/infer/run_inference.py` | `kind=infer` | 단독 추론·지연 측정 |

전처리와 품질 검사는 검출 실행 목록에 넣지 않는다.

### 2.3 축 3: 목적(`experiment.objective`) × 변경 대상(`change.target`) × 기법(`change.method`)

`experiment.objective`의 표준값은 다음과 같다.

| 값 | 의미 |
|---|---|
| `baseline_train` | 초기 기준선 모델 학습 |
| `baseline_eval` | 사전 학습·기준선 모델 개별 평가 |
| `compare` | 완료된 평가 두 건의 비교 |
| `ablation` | 단일 변수 효과 검증 |
| `tuning` | 하이퍼파라미터·임계값·후처리 탐색 |
| `improvement` | 오류 분석 가설 기반 성능 개선 실험 |
| `final_test` | 확정 조건의 최종 1회 `test` 평가 |
| `repro_check` | 동일 조건 재현성·회귀 검증 |
| `smoke` | 파이프라인·인프라 동작 점검 |

`change.target` 허용 값 (9종):

| 값 | 포함 범위 | `change.method` 예시 |
|---|---|---|
| `none` | 기준·사전 학습·무변경 재현 | `pretrained`, `baseline_repro` |
| `dataset` | 데이터 출처 추가·제외, 중복 제거, 라벨 정제, 분할 변경 | `dedup_v3`, `noisy_label_filter`, `split_v3` |
| `preprocessing` | 입력 해상도, 리사이즈 방식, 타일링 입력 | `imgsz_960`, `imgsz_1280`, `sahi_tile_2x2` |
| `augmentation` | 저조도·Copy-Paste·Cutout·Mosaic·Affine 조정 | `lowlight_aug`, `small_copypaste`, `occlusion_cutout` |
| `architecture` | 모델 계열, P2 헤드, 모델 스케일(`s→m`), 주의 모듈 | `p2_head`, `scale_m`, `backbone_swap` |
| `finetuning` | 사전 학습 초기화, freeze/unfreeze, 2단계 학습, 손실·EMA·close-mosaic | `vanilla_finetune`, `close_mosaic_10`, `two_stage_ft` |
| `hyperparameter` | 학습률, 스케줄, 배치, 에폭, weight decay, warmup, 시드 | `lr_cosine`, `batch_32`, `wd_5e4` |
| `postprocess` | `conf`, NMS `iou`, Soft-NMS, Temperature Scaling, 타일 병합 | `nms_iou_065`, `soft_nms`, `temp_scaling` |
| `evaluation` | 평가 프로토콜·지표·메타데이터 기준 변경 | `protocol_v2`, `metadata_v2` |

- 단일 변수 변경이 원칙이다(`change.scope=single`).
- 불가피하게 2개 이상 축을 동시에 바꾸면 주 축을 `change.target`에 쓰고, `change.scope=multi`와 `change.secondary_targets`(쉼표 구분, 예: `preprocessing,augmentation`)를 함께 기록한다.

---

## 3. Experiment and Run Lifecycle Policy

### 3.1 Experiment 생성·분리 기준

[작업과 데이터셋](mlflow-tracking-spec.md#3-experiment-이름-규칙)이 같으면 같은 Experiment에 기록한다.
모델, 시드와 실행 시각은 Run별로 구분한다.
기본 실험의 작업은 `kind`, 데이터셋 약칭은 `dataset.alias`에서 찾는다.
실험 안에서 Run을 찾을 때는 `experiment.type`, `experiment.objective`, `model.role` 태그를 확인한다.
스모크는 로컬에만 기록한다. 단독 추론은 `tracking.kind=none`으로 MLflow 기록을 끈다.

### 3.2 Run 생성 및 상태 수명주기

| 작업 | 실행을 구분하는 기준 |
|---|---|
| 새 학습 | 학습 한 번에 `train` 실행 한 건을 만든다 |
| 기존 학습 재개 | 원래 실행에 시도를 추가한다. MLflow를 썼다면 기존 `mlflow.run_id`를 유지한다 |
| 단독 추론 | 별도 `infer` 실행을 만든다. 평가 내부 추론은 해당 평가와 같은 실행이다 |
| 독립 평가 | 모델 하나, 분할 하나, 추론·평가·후처리 조건 한 조합마다 `eval` 실행을 만든다 |
| 평가 비교 | 두 평가의 변화량을 계산할 때마다 `compare` 실행을 새로 만든다 |

로컬 스키마 2의 최상위 `status`는 실행 전체 상태다.
학습은 최초 시도 `execution`과 재개 이력 `resumes`를 보존한다.
[기록 변환](../../../../src/tracking/rundir.py)은 학습 시도의 `interrupted`를 최상위 `cancelled`로 표시한다.

- 학습이나 평가가 끝났는지는 `status=completed`로 확인한다.
- [로컬 비교](../../../../src/eval/comparison.py)는 `experiment_status=invalid`인 입력을 거부한다.
- MLflow에 기록한 평가를 보고할 때는 `FINISHED`와 `experiment.status=valid`를 확인한다.
  [실패와 무효 처리](mlflow-tracking-spec.md#78-실패무효-run)는 지표와 구분한다.
- [비교 실행](mlflow-tracking-spec.md#8-비교-run)은 두 평가를 별도로 참조한다.

---

## 4. Run Naming Convention

### 4.1 로컬 실행 폴더 및 MLflow Run Name

실행 폴더는 한국 시각을 사용한다. MLflow에는 같은 폴더명 전체와 모델명을 표시한다. [실행명 규칙](mlflow-tracking-spec.md#4-run-이름-규칙)을 따른다.
기준 모델은 Hydra 설정, 가중치 SHA-256, DVC 데이터 버전과 평가 프로토콜을 함께 지정한다.
모델 별칭과 Registry 등록은 선택 사항이다. `run.json`의 `run_id`와 `mlflow.run_id`를 구분한다.

## 5. Tagging Schema와 MLflow 기록 책임

### 5.1 Tagging Schema

아래 표는 학습과 평가의 확장 태그다.
값이 없는 참조는 `none`으로 표시한다. 출처 확인에 실패하면 `unknown`일 수 있다.
비교 실행의 태그는 [비교 Run](mlflow-tracking-spec.md#8-비교-run)에서 확인한다.

| 그룹 | Tag | 값 / 설명 | Train | Eval |
|---|---|---|:---:|:---:|
| 분류 | `experiment.type` | `training`, `evaluation` | O | O |
| 분류 | `experiment.objective` | 2.3절 표준값 | O | O |
| 분류 | `experiment.status` | `running`, `valid`, `invalid`, `failed`, `interrupted` | O | O |
| 변경 | `change.target` | 2.3절 9종 | O | O |
| 변경 | `change.method` | `snake_case` 기법명 | O | O |
| 변경 | `change.scope` | `single`, `multi` | O | O |
| 변경 | `change.secondary_targets` | 보조 변경 축 쉼표 목록 또는 `none` | O | O |
| 모델 | `model.variant` | 학습 구조, 변경 기법 또는 명시한 `naming.variant` | O | 지정 시 |
| 모델 | `model.family` | `configs/train/model/` 이름 (예: `yolo9_p2-s`) | O | O |
| 모델 | `model.id` | 레지스트리 ID (학습 시 `<모델>.<로컬 실행 UUID 앞 8자>.best`) | O | O |
| 모델 | `model.role` | `initial_baseline`, `finetuned`, `current_best`, `candidate` | O | O |
| 모델 | `model.logged_id` | 연결된 MLflow `LoggedModel` ID (`m-...`) | O | O |
| 데이터 | `dataset.name` | 데이터셋 이름 (예: `detect-person-all-640`) | O | O |
| 데이터 | `dataset.version` | `<dataset.name>@<dataset_hash>` | O | O |
| 데이터 | `dataset.source` | 원본 데이터셋 폴더 이름. 여러 개면 쉼표로 잇는다 | O | O |
| 데이터 | `dataset.split_hash` | 분할 구성 SHA-256 앞 12자리 | O | O |
| 평가 | `eval.split` | `val`. 이전 3분할 재현에는 `test`도 사용 | - | O |
| 계보 | `train.run_id` | 가중치를 만든 학습의 MLflow Run ID. `initial_baseline`은 `none` | `none` | O |
| 계보 | `baseline.run_id` | 비교 기준 Run의 MLflow Run ID (`none` 허용) | O | O |
| 계보 | `current_best.run_id` | 실행 시점 `current_best` 평가 MLflow Run ID | O | O |
| 계보 | `source.run_id` | 출발 가중치가 있는 로컬 `run.json`의 `run_id` | O | - |
| Diff | `diff.has_changes` | `true`, `false` | O | O |
| Diff | `diff.count` | 변경 키 개수 문자열 (예: `"2"`) | O | O |
| Diff | `diff.summary` | 핵심 변경 최대 3건 요약 (200자 이내) | O | O |
| 코드 | `mlflow.source.git.commit` | MLflow 기본 Git 커밋 해시 태그 | O | O |
| 코드 | `mlflow.source.git.branch` | MLflow 기본 Git 브랜치 태그 | O | O |
| 코드 | `code.git_dirty` | `true`, `false` | O | O |
| 로컬 | `local.run_id` | 로컬 `run.json` UUID | O | O |
| 로컬 | `local.run_dir` | 저장소 기준 상대 경로 | O | O |
| 호환 별칭 | `model`, `dataset`, `purpose`, `run_dir` | 기존 검색 쿼리 하위 호환용(Phase 2 기간 병행) | O | O |

- [학습 설명](../../../../src/tracking/train.py)은 선택 사항이다. `tracking.description`에 문자열을 지정한다.
- [평가 설명](mlflow-tracking-spec.md#74-description)은 MLflow를 쓸 때 필수다.
  기본값에서 비어 있는 `tracking.description.objective`를 채운다.

### 5.2 Parameters · Metrics · Tags · Artifacts · Native Entities 책임 구분

| MLflow 영역 | 기록 책임 | 기록하지 않는 것 |
|---|---|---|
| **Datasets (`log_input`)** | 학습·추론·평가 입력 데이터셋 메타데이터(이름, 해시 digest, 경로 URI, `context`) — 6.1절 | 이미지·COCO JSON 원문 복사 |
| **Models (`LoggedModel` · Registry)** | External 모델 개체(`m-...`), 버전, 승격 Alias(`@champion`, `@challenger`, `@baseline-*`), 데이터셋별 평가 지표 연결 — 6.2절 | 불필요한 임시 체크포인트(`last.pt`) |
| **Tags** | Taxonomy 분류, 필터·검색 키, 계보 ID, 상태, Diff 요약, 코드·로컬 역참조, Description | 수치 지표, 긴 JSON, 대용량 리스트 |
| **Parameters** | 재현에 필요한 불변 입력값 — 학습 하이퍼파라미터(`epochs`, `batch` 등), 모델·가중치 해시(`model.*`), 추론·평가 프로토콜(`inference.*`, `eval.*`), 실행 환경(`env.*`) | 런타임 결과 지표, 상태값 |
| **Metrics** | 에폭별 `train/*`, `val/*`, `lr/*`와 별도 수집한 `system/*`. 추론은 `infer/*`, 평가는 `eval/<split>/*`와 `eval/latency/*`, 비교는 `delta/*` | 문자열, 해시, 불리언 |
| **Artifacts** | [학습 설정과 진행 이력](mlflow-tracking-spec.md#53-artifacts), `log.txt`, `run.json`, 추론 예측, [평가 예측과 판정](mlflow-tracking-spec.md#77-artifacts), 평가·비교 결과표 | 기본 설정의 학습 가중치, `tracking.log_predictions=false`일 때 평가의 `predictions.json`과 `matches.jsonl` |

---

## 6. MLflow 3.18.0 네이티브 Dataset · Model 연동 규격 (`lab` 실증 완료)

2026-12-11 `lab` 컨테이너(MLflow 3.18.0)의 임시 SQLite DB에서 아래 API와 교차 Experiment 연동을 직접 실행해 통과를 확인했다.
이미지 파일이나 `.pt` 가중치를 중복 복사하지 않고 MLflow UI의 **Datasets**와 **Models** 화면을 네이티브로 채운다.

### 6.1 Dataset 네이티브 기록 (`MetaDataset` + `mlflow.log_input`)

- 학습을 시작할 때와 평가를 기록할 때 `log_dataset_input`을 호출한다.
- [`build_meta_dataset`](../../../../src/tracking/common.py)은 로컬 데이터셋의 URI를 쓴다.
  이름은 `<데이터셋>:<분할>`이다. `digest`는 데이터셋 해시의 앞 8자다.
- `mlflow.log_input`에 `dataset.source`, `dataset.split_hash`, `dataset.version` 태그를 전달한다.
  `dataset.version`은 `<데이터셋>@<데이터셋 해시>`다.

- **`context` 매핑**:

| 실행 | 입력 데이터셋 `name` | `context` | 비고 |
|---|---|---|---|
| 학습 Run (`train`) | `<dataset>:train`, `<dataset>:val` | `training`, `validation` | 학습·검증 입력을 둘 다 등록 |
| 평가 Run (`val`) | `<dataset>:val` | `validation` | 평가 대상 분할만 등록 |
| 평가 Run (`test`) | `<dataset>:test` | `testing` | 기존 3분할에 한정한다. 출처별 지표는 같은 예측으로 집계한다 |

- **저장 비용**: SQLite `datasets`·`inputs`·`input_tags` 테이블에 메타데이터 행만 추가된다. 이미지와 COCO JSON은 복사하지 않는다.
- **UI 효과**: `Runs` 기본 표의 **Datasets** 열에 데이터셋 칩이 바로 표시되며, 클릭 시 동일 데이터셋을 쓴 모든 Run을 필터링한다.

### 6.2 Model 네이티브 기록 (`create_external_model` + `log_metrics` + `Model Registry`)

외부 사전학습 가중치는 프로젝트 루트의 `weights/Libre*.pt`에서 읽는다.
학습 가중치는 [모델 레지스트리](../../../../configs/eval/models.yaml)의 `weights` 경로에서 읽는다.
기준선 학습 5개는 `outputs/workspace/detect/<timestamp>/weights/best-epoch-0050.pt`다.
학습을 연장하면 실행 안의 `best.pt`와 `last.pt`가 바뀐다.
평가에는 구간 최고점 사본을 쓴다. [연장 직전 종료본](../data/dvc-tracking.md#1-추적-대상)은 별도로 보관한다.
`mlflow.create_external_model`은 가중치 파일을 복사하지 않고 모델과 지표를 연결한다.
[학습 추적 설정](../../../../configs/train/tracking/mlflow.yaml)의 `register_model` 기본값은 `false`다.
Model Registry에 버전을 등록하려면 이 옵션을 켠다.

| 계층 | MLflow 3.18.0 API (실증 완료) | 기록 시점과 동작 | UI 표시 위치 |
|---|---|---|---|
| **External LoggedModel** | `mlflow.create_external_model(name, source_run_id, model_type="object-detection", params, tags, experiment_id)` | 학습 완료 시(학습 가중치, 학습 그룹) 또는 사전 학습 모델 첫 등록 시(평가 그룹) 1개 생성. `.pt` 복사 없음 | Experiment **Models** 탭, `Runs` 표의 **Models** 열 |
| **교차 Experiment 평가 연결** | `mlflow.log_input(model=LoggedModelInput(model_id=lm_id))` + `mlflow.log_metrics(metrics, step=0, model_id=lm_id, dataset=ds)` | 평가 그룹의 Run이 학습 그룹에 생성된 `LoggedModel` ID에 `val`·`test` 지표를 직접 부착 (`lab` 교차 Experiment 통과 확인) | **Models** 탭에서 모델별·데이터셋별 평가 지표 비교 |
| **Model Registry** | `mlflow.register_model(f"models:/{lm.model_id}", "person-detector")` + `MlflowClient.set_registered_model_alias("person-detector", alias, version)` | 공식 모델(기준 가중치·후보 모델·기준 모델)만 버전 등록. 가중치 복사 없이 `models:/<model_id>` URI로 등록 | 상단 전역 **Models** 탭 (`person-detector`) |

- **`LoggedModel` 이름 제약 (MLflow 3.18.0 검증)**:
  - `/`, `:`, `.`, `%`, `"`, `'` 문자는 금지된다(`yolo9_p2-s.04c4875f.best` 불가).
  - 새 학습은 `<모델>__<로컬 실행 UUID 앞 8자>`로 기록한다. 이관된 학습 5건은 기존 모델별 표시 이름을 유지한다.
- **Registered Model과 MLflow 3 표준 Alias 규칙** (구 Stage `Staging`/`Production` 대신 Alias 사용):
  - Registered Model 이름: 연구 문제당 1개 — `person-detector` (향후 `person-tracker`).
  - Alias 매핑:
    - `@champion` ↔ `model.role = current_best` (확정된 기준 모델 1개, `configs/eval/models.yaml`의 `current_best`와 일치)
    - `@challenger` ↔ `model.role = candidate` (평가·승격 검토 중인 후보)
    - `@baseline-<family>` ↔ `model.role = initial_baseline` (예: `@baseline-yolo9s`, `@baseline-dfines`)
- **로컬 레지스트리(`configs/eval/models.yaml`)와의 관계**:
  - 오프라인·재현 검증용 Source of Truth는 `configs/eval/models.yaml`이다(`weights`, `weights_sha256`, `class_map`, `train_run_dir`).
  - `models.yaml` 각 항목에 선택 필드 `logged_model_id`(`m-...`), `registry_version`을 더해 MLflow와 양방향 연결한다.
  - 학습 중 상태 추적이 필요하면 `mlflow.initialize_logged_model(...)` → 완료/실패 시 `mlflow.finalize_logged_model(model_id, LoggedModelStatus.READY | FAILED)` 패턴을 쓴다.

---

## 7. outputs와 MLflow, FiftyOne에서 실행 찾기

[실행별 위치](../../../../outputs/reports/index.md#실행별-위치)에서 종류와 시각을 찾는다.
같은 행에 로컬 기록, MLflow 링크와 FiftyOne 검색어가 있다.
기본 혼합 검증본은 `eval_mix-f1`, 110 전용은 `eval_110-f1`이다.
혼합 검증본에서 110 이미지만 골라도 지표는 혼합 분할 전체 기준이다.

#### 실행 기록을 게시하는 순서

[프로젝트 전체 흐름](../../../../README.md#실험-흐름과-디렉토리-구조)에서 학습·추론·평가·비교는 각각 별도 실행이다.
기본 Compose 환경에서는 MLflow가 게시한 기록의 기준 원본이다. 작업 폴더에서는 같은 파일을 상대 링크로 연다.

```mermaid
flowchart TD
    L["lab 실행"] -->|파라미터·지표·태그| DB["MLflow Tracking · mlflow.db"]
    L -->|실행 중 기록| W["workspace · 작업 파일"]
    W -->|기록을 마친 파일 업로드| A["MLflow 아티팩트"]
    A --> H{"SHA-256 검증과 매니페스트 게시 성공?"}
    H -->|예| S["작업 파일을 상대 링크로 교체"]
    H -->|아니요| K["작업 파일 보존"]
    K -->|sync_mlflow.py로 재시도| A
    S -->|학습 재개 전| R["수정할 파일을 독립 파일로 복원"]
    S --> P["reports · 실행 색인과 분석표"]
```

[게시 코드](../../../../src/tracking/run_archive.py)는 파일 목록과 해시를 `vision-manifest.json`에 기록하고
매니페스트의 해시를 `vision.manifest_sha256` 태그로 남긴다.
게시 실패 시 [동기화 절차](../../../../README.md#실험-파일-저장과-복원)를 따른다.
`workspace/`에는 미게시 파일, 로컬 전용 실행과 가중치도 남으므로 폴더 전체를 삭제하지 않는다.

#### 디스크에서 원본과 링크 찾기

아래는 실행 유형별 대표 파일을 합쳐 그린 예다. `→`는 상대 링크를 뜻한다.
각 링크의 대상은 해당 실행의 MLflow 아티팩트 루트를 기준으로 표시했다.

```text
outputs/
├── mlflow/
│   ├── mlflow.db                              # 실행 ID, 파라미터, 지표, 태그
│   └── artifacts/<experiment_id>/<mlflow_run_id>/artifacts/
│       ├── vision-manifest.json
│       ├── log.txt, run.json, config.yaml, overrides.yaml, config_diff.json
│       ├── progress.json, status.json, summary.json           # 학습
│       ├── train_config.initial.yaml, train_config.yaml
│       ├── profiling/resources.jsonl
│       ├── predictions.json, latency.json                     # 추론·평가
│       ├── matches.jsonl, per_image.csv, slices.csv           # 평가
│       ├── confusion_matrix.csv, curves/, figures/, qualitative/cases.csv
│       ├── metrics.json                                       # 평가·비교
│       └── comparison.csv, slices_delta.csv                   # 비교
├── workspace/
│   ├── detect/
│   │   ├── experiments.csv, EXPERIMENTS.md
│   │   └── <timestamp>/
│   │       ├── .hydra/config.yaml → config.yaml
│   │       ├── .hydra/overrides.yaml → overrides.yaml
│   │       ├── log.txt → log.txt
│   │       ├── run.json → run.json
│   │       ├── metrics.json → metrics.json
│   │       ├── predictions.json → predictions.json
│   │       ├── matches.jsonl → matches.jsonl
│   │       ├── qualitative/cases.csv → qualitative/cases.csv
│   │       ├── artifacts/figures/*.png → figures/*.png
│   │       ├── profiling/latency.json → latency.json
│   │       └── weights/                       # 기본 설정에서 로컬에 보관
│   │           ├── best.pt, last.pt, epoch-XXXX.pt
│   │           └── *.pt.dvc                   # DVC로 추적한 경우
│   └── sweeps/
├── fiftyone/
│   ├── val/{history.json,validation.json}     # 과거 실행 기준과 검증본 색인
│   ├── manual/validation.json                 # 수동 등록 색인
│   ├── notes/<평가 UUID>.csv                   # 직접 작성한 검토 기록
│   ├── audit/{train,val}/
│   └── exports/                               # 선택적 내보내기
└── reports/
    ├── index.md, lineage.md, dataset-inputs.csv
    ├── cross-dataset/generalization.csv
    └── <dataset>/
        ├── summary.csv, leaderboard.md
        └── comparison.md, metadata.md
```

선별 결과는 `qualitative/cases.csv`에서 읽는다.
관찰과 원인은 [검토용 표](../evaluation/qualitative-evaluation.md#검토용-표-만들기)에 따로 쓴다.

이관한 설치에는 `outputs/runs → workspace`, `outputs/data → fiftyone/audit` 호환 링크가 남을 수 있다.
기존 `inventory/`는 정리했다. [데이터 복구](../data/dvc-tracking.md#복구-순서)와 [검수 복구](ssot-spec.md#val-검수-복구-순서)는 별도 절차를 따른다.

#### 평가 두 건에서 검수 화면까지

[RF-DETR-S의 두 체크포인트](#rf-detr-s-50에폭과-100에폭-비교)를 같은 조건으로 평가한 예다.
비교의 변화량은 B에서 A를 뺀 값이다.

```mermaid
flowchart LR
    T["RF-DETR-S 학습<br/>train_mix-legacy"] -->|50에폭| A["평가 A<br/>eval_110-f1"]
    T -->|100에폭| B["평가 B<br/>eval_110-f1"]
    A & B --> C["비교 · B − A<br/>compare_110-f1"]
    A & B --> E["예측 · 판정 · 지표<br/>이미지별 집계"]
    C --> V["comparison.csv"]
    E & V -->|게시| M["MLflow"]
    M -->|신규 val 실행| R["UID · 분할 · 파일 검증"]
    M -->|history.json에 있는 실행| H["과거 실행 선택 대기"]
    H -->|fiftyone.review=true| R
    R -->|통과| F["FiftyOne<br/>eval_110-f1"]
    D["val 이미지 · 정답 · 메타데이터"] --> F
    F --> S["fiftyone-manual-state 볼륨 · /state"]
    F -->|연결 상태와 저장 뷰 링크| M
```

### 7.1 로그 계층 구조

[실행명](mlflow-tracking-spec.md#4-run-이름-규칙)의 시각으로 작업 폴더를 찾는다.

| `run.json`의 `kind` | 로컬에서 확인할 파일 | MLflow 기본 기록 | FiftyOne에서 확인할 내용 |
|---|---|---|---|
| `train` | `progress.json`, `weights/`, `artifacts/figures/` | 에폭별 `train/loss`, 검증한 에폭의 `val/mAP50-95`, 시스템 지표 | 학습 중 검증은 별도 뷰를 만들지 않는다 |
| `eval` | `metrics.json`, `predictions.json`, `matches.jsonl`, `per_image.csv`, 조건별 `slices.csv` | `eval/val/AP50-95`, `eval/val/fixed/f1` 등 | 전체 분할 지표, TP·FP·FN과 `qualitative/cases.csv`의 유형별 사례 |
| `compare` | `metrics.json`, `comparison.csv`, 조건별 `slices_delta.csv` | `delta/coco/AP50-95` 등과 두 평가의 ID | 같은 분할의 지표 차이(B − A)와 개선·악화 사례 |
| `infer` | `predictions.json` | `infer/*` 지표와 예측 파일 | [평가로 재사용](../evaluation/eval-inference-architecture.md#기존-예측-재사용)한 뒤 판정 확인 |
| `smoke` | 학습 동작 확인용 로그와 가중치 | 로컬 전용 | 해당 없음 |

설정은 `.hydra/`, 상태와 출처는 `run.json`, 로그는 `log.txt`에서 확인한다.
`kind`는 실행 유형이고 `splits`는 실제 분할이다.
`progress.json`은 에폭당 한 줄이다. `predictions.json`은 이미지별 예측 배열이다.

### 7.2 기록 책임

- MLflow에 게시한 파일은 작업 폴더에서 상대 링크로 연다.
  가중치와 미게시 파일은 [별도 보존](ssot-spec.md#5-별도-보존이-필요한-기록)한다.
- FiftyOne은 게시 파일을 읽어 검수 뷰를 만든다. 검수 태그와 뷰는 `/state` 볼륨에 남는다.
- 데이터 검사는 `outputs/fiftyone/audit/val/`, 학습 라벨 검수는 `outputs/fiftyone/audit/train/`에 기록한다.

### 7.3 같은 실행을 세 곳에서 대조하기

1. 색인에서 시각을 눌러 `run.json`을 연다.
2. 모델명 링크를 연다. [실행 ID](ssot-spec.md#1-같은-실행인지-확인한다)가 `mlflow.run_id`와 일치해야 한다.
3. MLflow의 **Description → FiftyOne**에서 판정을 연다.
   **mAP · F1**에서 지표를 확인한다. **MLflow ↗**로 원본 Run을 다시 연다.

#### RF-DETR-S 50에폭과 100에폭 비교

같은 학습의 두 체크포인트를 110 전용 검증셋에서 평가했다.
두 평가는 `eval_110-f1`에 모인다. 비교 결과는 `compare_110-f1`에서 찾는다.
아래 링크는 해당 기록이 있는 로컬 환경에서 열린다.

| 단계 | 작업 폴더의 `run.json` | MLflow Run |
|---|---|---|
| 학습 | [2026-12-10-07-08-43-000000](../../../../outputs/workspace/detect/2026-12-10-07-08-43-000000/run.json) | [train_mix-legacy](http://127.0.0.1:5000/#/experiments/9/runs/a5ad5059977f44ab9a613849c0ca8c6f) |
| 평가 A · `epoch-0050.pt` | [2026-12-23-16-10-10-791060](../../../../outputs/workspace/detect/2026-12-23-16-10-10-791060/run.json) | [eval_110-f1 · epoch50](http://127.0.0.1:5000/#/experiments/12/runs/36aa76cc03e248ad92b387e44a34d56f) |
| 평가 B · `epoch-0100.pt` | [2026-12-23-16-25-48-839689](../../../../outputs/workspace/detect/2026-12-23-16-25-48-839689/run.json) | [eval_110-f1 · epoch100](http://127.0.0.1:5000/#/experiments/12/runs/49434e65899b4a4d861c1420c385aab2) |
| 비교 · B − A | [2026-12-23-16-41-22-333576](../../../../outputs/workspace/detect/2026-12-23-16-41-22-333576/run.json) | [compare_110-f1](http://127.0.0.1:5000/#/experiments/13/runs/2e42d079ec194d8fb1ef81e00b6f8c76) |

[비교 지표](../../../../outputs/workspace/detect/2026-12-23-16-41-22-333576/metrics.json)에서 AP50–95는 0.009701 낮아졌다.
신뢰도 0.25, IoU 0.50에서 오검출은 768건 줄었다. 미검출은 1,305건 늘었다.
[이미지별 비교표](../../../../outputs/workspace/detect/2026-12-23-16-41-22-333576/comparison.csv)의 `image_id`로 사례를 대조한다.

위 세 평가·비교 Run은 과거 실행이다.
비교 Run에 `fiftyone.review=true`를 지정하면 순위별 이미지가 열린다.
두 모델의 예측도 보려면 평가 A와 B를 각각 선택한다.
[eval_110-f1](http://127.0.0.1:5151/datasets/eval_110-f1)에서
`rfdetr-s · epoch50 vs epoch100`을 검색한다.
`improved`와 `degraded`를 각각 연다.

두 비교 뷰의 도구 모음에는 mAP 50–95 차이 −0.0097과 F1 차이 −0.0049가 보인다.
**MLflow ↗**를 누르면 위 표의 `compare_110-f1` Run으로 돌아간다.

### 7.4 평가 결과가 보이지 않을 때

`.env`를 설정한 뒤 프로젝트 루트에서 서비스 상태를 확인한다.

```bash
docker compose --profile review ps --format "table {{.Service}}\t{{.State}}\t{{.Ports}}"
```

두 서비스를 시작했다면 `mlflow`와 `fiftyone`이 `running`으로 표시된다.
호스트 포트는 각각 5000과 5151이다.

| 증상 | 확인할 항목 |
|---|---|
| 로컬에만 평가 결과가 있다 | `tracking.kind`, `run.json`의 상태와 `mlflow.run_id`, `log.txt`를 확인한다. MLflow 사용 시 [평가 목적](mlflow-tracking-spec.md#74-description)을 `tracking.description.objective`에 입력한다 |
| MLflow에서 학습 가중치에 `pretrained`가 표시된다 | [평가 기본값](../../../../configs/eval/evaluate.yaml)의 `tracking.change_method`가 `pretrained`다. 모델 ID에 맞게 [`tracking.change_target`과 `tracking.change_method`](mlflow-tracking-spec.md#73-확장-tags)를 지정한다 |
| FiftyOne에 검증 이미지만 있다 | [선택 대기](mlflow-tracking-spec.md#fiftyone-연결-상태)인지 확인한다. 검증본의 UID, val 분할과 고정 판정 조건을 대조한다 |
| 새 평가 뷰가 없다 | [검수 설정](../../../../README.md#val-평가와-비교-자동-연결)을 확인한다. `docker compose logs fiftyone`에서 해당 Run ID를 찾는다 |
| 개선·악화 뷰가 없다 | 비교 Run의 선택 여부와 양쪽 입력을 확인한다. `comparison.csv`에서 해당 방향의 `rank`를 찾는다 |

## 8. Experiment Lineage Structure

아래는 P2 구조 차이를 검증할 때의 연결 계획이다.
같은 혼합 v2 val에서 두 모델을 각각 평가한다.
출처와 비교 방향은 [비교 규칙](../evaluation/evaluation-protocol.md#10-비교-규칙)을 따른다.
현재 `current_best`는 지정하지 않았다.

```mermaid
flowchart LR
    T1["YOLO9-S 학습"] --> W1["첫 50에폭 최고점 A"]
    T2["YOLO9-P2-S 학습"] --> W2["첫 50에폭 최고점 B"]
    W1 --> A["평가 A"]
    W2 --> B["평가 B"]
    D["혼합 v2 val과 동일한 평가 조건"] --> A
    D --> B
    A -->|run_a| C["비교 B − A"]
    B -->|run_b| C
    C --> M["MLflow 변화량"]
    C --> I["comparison.csv 이미지별 판정"]
```

- `source_model.run_id`는 원본 학습의 로컬 UUID다. 외부 원본이면 `null`이다.
- `train.run_id` 태그는 연결된 학습의 MLflow Run ID다.
- `source_models.run_a`와 `source_models.run_b`에는 양쪽 평가와 원본 모델을 기록한다.

### 8.1 모델 역할별 참조 규칙

| 모델 역할 (`model.role`) | `train.run_id` | `baseline.run_id` | `current_best.run_id` | Registry Alias |
|---|---|---|---|---|
| `initial_baseline` | `none` (외부 원본) | `none` | 현재 `current_best` 또는 `none` | `@baseline-<family>` |
| `finetuned` | 해당 학습 Run ID | 기준 가중치 평가 Run ID | 현재 `current_best` 또는 `none` | (선택) |
| `current_best` | 해당 학습 Run ID | 이전 기준 평가 Run ID | 자신 이전의 `current_best` 또는 `none` | `@champion` |
| `candidate` | 해당 학습 Run ID | 실험 대조군 평가 Run ID | 현재 `current_best` 평가 Run ID | `@challenger` |

- **대표 조회 쿼리 (MLflow UI)**:
  - 특정 변경 대상 실험만 보기: ``tags.`change.target` = 'augmentation' AND tags.`experiment.status` = 'valid'``
  - 특정 학습 Run의 모든 평가 Run 찾기 (`eval_<데이터셋 약칭>`): ``tags.`train.run_id` = '<학습 Run ID>'``
  - 기준 모델 대비 후보 비교 (`eval_<데이터셋 약칭>`): ``tags.`current_best.run_id` = '<best Run ID>' AND tags.`eval.split` = 'val'``

---

## 9. Configuration Diff Specification

학습과 평가는 `tracking.common.record_config_diff`를 호출한다.
`tracking.config_diff`가 기준 Run과의 설정 차이를 계산한다.

### 9.1 기준 설정 로드 순서

1. `baseline.run_id`가 `none`이면 diff를 비운다(`change_count=0`, `diff.has_changes=false`).
2. `baseline.run_id`로 MLflow에서 기준 Run 메타데이터(`local.run_dir` 또는 `run_dir` tag)를 읽는다.
3. [설정 조회 코드](../../../../src/tracking/common.py)가 로컬 `.hydra/config.yaml`을 먼저 찾는다. 없으면 MLflow 아티팩트를 확인한다.
4. 둘 다 읽을 수 없으면 경고 로그를 남기고 `status="baseline_config_unavailable"`로 기록하며 실행은 중단하지 않는다.

### 9.2 비교 규칙과 무시 키

중첩 딕셔너리를 점 표기법(`train.imgsz`, `inference.iou`)으로 평탄화해 키 단위로 비교한다.

- **비교 무시 키 (`DEFAULT_IGNORED_KEYS`)**:
  `name`, `resume`, `run_dir`, `output_root`, `project`, `log_level`, `log_levels`, `tracking.uri`, `tracking.description`, `tracking.baseline_run_id`, `tracking.current_best_run_id`.
- 학습 Run은 `config.yaml` 전체(무시 키 제외)를 비교한다.
- 평가는 해당 평가 설정을 비교한다. 학습 조건은 원본 학습 기록을 열어 확인한다.

`change_count=0`일 때는 [설정 차이 계산](../../../../src/tracking/config_diff.py)의 `status`부터 확인한다.

| `status` | 0의 의미 | 확인할 일 |
|---|---|---|
| `ok` | 비교한 키에서 차이가 없다 | 제외한 키와 모델의 가중치 출처를 따로 본다 |
| `no_baseline` | 비교 대상을 지정하지 않았다 | `tracking.baseline_run_id`를 확인한다 |
| `baseline_config_unavailable` | 기준 설정을 읽지 못했다 | 기준 실행의 로컬 설정과 MLflow 아티팩트를 확인한다 |

### 9.3 파일 형식 (`<run_dir>/.hydra/config_diff.json`)

기존 YOLOX-S에서 데이터와 해상도를 바꾼다고 가정한 예시다.

```json
{
  "schema_version": 1,
  "status": "ok",
  "baseline_run_id": "d97b9359e3cb4820bc896de87bcdb443",
  "baseline_run_name": "2026-12-08-15-11-23-000000",
  "ignored_keys": [
    "log_level", "log_levels", "name", "output_root", "project", "resume",
    "run_dir", "tracking.baseline_run_id", "tracking.current_best_run_id",
    "tracking.description", "tracking.uri"
  ],
  "changed": [
    {"key": "data", "baseline": "detect-person-all-640", "current": "detect-person-all-960"},
    {"key": "train.imgsz", "baseline": 640, "current": 960}
  ],
  "added": [],
  "removed": [],
  "change_count": 2,
  "summary": "data:detect-person-all-640->detect-person-all-960, train.imgsz:640->960"
}
```

- MLflow 반영: `<run_dir>/.hydra/config_diff.json`을 아티팩트로 업로드하고, `diff.has_changes`, `diff.count`, `diff.summary`(최대 200자) tag를 함께 기록한다.

---

## 10. 이전 실행을 읽을 때

> [!note] 갱신됨 (2026-12-29)
> [초기 분류](../adr/adr-0009-experiment-classification-and-log-separation.md)의 실험명과
> [유형별 폴더](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md)는 이전 기록에 남아 있다.
> 현재는 [작업별 실험명](../adr/adr-0014-task-first-experiments.md)과 시각별 폴더를 쓴다.

초기 이관 대상은 학습 5건, 평가 19건, 비교 폴더와 데이터 검사 결과 1건이었다.
2026-12-20에 구 통합 실험 26건은 운영 DB에서 제거했다.
기존 순번으로 실행을 구분하기 어려우면 로컬 UUID와 MLflow Run ID를 대조한다.
