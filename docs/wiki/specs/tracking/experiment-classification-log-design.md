---
type: spec
version: "0.6.0"
tags: [mlflow, logging, taxonomy, lineage, config-diff, dataset-tracking, model-registry, architecture]
phase: [2]
sources: ["wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/specs/training/training-logging-design.md", "wiki/specs/evaluation/eval-inference-architecture.md", "wiki/specs/evaluation/evaluation-protocol.md", "wiki/specs/adr/adr-0004-short-run-dataset-names.md", "wiki/specs/adr/adr-0005-processed-dataset-names.md", "wiki/specs/adr/adr-0006-mlflow-experiment-names.md", "wiki/specs/adr/adr-0009-experiment-classification-and-log-separation.md", "wiki/specs/adr/adr-0010-local-folder-matches-mlflow-run-name.md", "wiki/specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md", "wiki/GLOSSARY.md"]
created: 2026-12-11
updated: 2026-12-20
---

# 실험 분류 및 로그 계층 분리 설계

보행자 검출 실험의 분류, 로컬 파일과 MLflow 기록을 정의한다.
[실험과 실행](../../GLOSSARY.md#학습과-실험-기록)의 관계는 3절, 폴더와 표시 이름은 4절에서 다룬다.
MLflow 3.18.0의 네이티브 **Datasets**와 **Models**(`LoggedModel` · `Model Registry`) 연동 기준도 함께 정의한다.
사용자는 2026-12-11에 실험 분류와 로그 분리 규칙을 승인했다. [ADR-0009](../adr/adr-0009-experiment-classification-and-log-separation.md)

> [!note] 승인본 (`0.1.0`, 2026-12-11)
> 사용자가 결정 항목 6건(`1B, 2A, 3A, 4A, 5A, 6A`)을 확정하고 [ADR-0009](../adr/adr-0009-experiment-classification-and-log-separation.md)를 승인했다.
> `smoke`는 로컬 전용이며 MLflow 기록을 금지한다(`1B`).

## 1. 목표와 현재 구조 진단

### 1.1 목표

- 실험의 생성·분리 기준을 명확히 정한다.
- 목적과 변경 대상별로 실험을 검색·필터링한다.
- 학습 Run과 평가 Run, 기준 모델과 후보 모델의 참조 관계를 추적한다.
- MLflow UI 기본 화면에서 Run 이름, **Datasets**, **Models**가 중복 복사 없이 바로 보이게 한다.
- 비교 기준 대비 설정 차이(Configuration Diff)를 자동 기록한다.
- 6종 로그의 저장 위치, 관리 책임, Source of Truth(SoT)를 확정해 중복을 줄인다.
- 기존 MLflow 기록 26건과 로컬 실행 폴더의 호환성을 유지한다.

### 1.2 현재 저장소 진단 (2026-12-11 기준)

2026-12-11 당시 `outputs/mlflow/mlflow.db`와 코드(`d130d53`, MLflow 3.18.0)를 점검했다.

| 문제 | 현재 상태 | 영향 |
|---|---|---|
| Experiment 혼재 | `person-detection`(ID `1`) 하나에 학습 7건(`run-001`~`run-007`)과 평가 19건(`run-001`~`run-019`) 총 26건이 섞여 있다 | UI 기본 표에서 학습 열(`train/*`, `val/*`)과 평가 열(`eval/*`)이 서로 빈 값으로 섞인다 |
| Run 이름 충돌 | `train.rundir`의 `run-NNN`을 MLflow 표시 이름으로 그대로 쓴다 | `run-001`~`run-007` 이름이 학습과 평가에 중복된다. 목록만 보고 모델·분할·변경 대상을 알 수 없다 |
| Models · Datasets 탭 공백 | DB 기준 `registered_models=0`, `logged_models=0`, `datasets=0`, `inputs=0`이다. 모델·데이터셋을 일반 Tag와 `log_artifact("best.pt")`로만 남긴다 | MLflow UI의 **Models** 탭과 `Runs` 기본 표의 **Datasets**·**Models** 열이 전부 비어 있다 |
| 거친 Taxonomy | `eval.tracking.ALLOWED_CHANGE_TARGETS`가 6종(`none`, `model`, `data`, `training`, `postprocess`, `evaluation`)뿐이다 | `Dataset`·`Preprocessing`·`Augmentation`, `Architecture`·`Fine-tuning`·`Hyperparameter`를 구분할 수 없다 |
| Config Diff 부재 | 학습은 CLI 변경(`overrides.yaml`)만 저장한다. 평가는 diff 기록이 없다 | 비교 기준 대비 실제 무엇이 달라졌는지 Run 간 수동 대조가 필요하다 |
| 저장 경계·중복 | 단독 추론(`scripts/infer/run_inference.py`)이 `outputs/eval/`에 쓴다. 평가의 `per_image.csv`(~4 MB)와 `qualitative/*.jpg`를 MLflow에도 올린다 | 추론과 평가 산출물이 섞이고, 로컬과 MLflow 아티팩트에 대용량 파일이 중복 저장된다 |

---

## 2. Experiment Classification Taxonomy

모든 실험은 3개 직교 축으로 분류한다.

### 2.1 축 1: 연구 문제 (`research.problem`)

| 값 | 범위 | 비고 |
|---|---|---|
| `person-detection` | 보행자 객체 검출 (Phase 0~2) | 현재 활성 |
| `person-tracking` | 보행자 추적 (Phase 3 후보) | 향후 추가 |
| `person-segmentation` | 보행자 분할 (Phase 3 후보) | 향후 추가 |

### 2.2 축 2: 실행 성격 (`experiment.type`)

| 값 | 실행 스크립트 | MLflow 기록 | 설명 |
|---|---|---|---|
| `training` | `scripts/train/run_training.py` | 예 (학습 실험명) | 정식 모델 학습·재개 |
| `evaluation` | `scripts/eval/evaluate.py` | 예 (평가 실험명) | 고정 프로토콜 정량·slice·정성 평가 |
| `smoke` | `scripts/train/run_training.py experiment=smoke` | 아니오 (로컬 전용, MLflow 금지) | 1 epoch 동작 점검 |
| `inference` | `scripts/infer/run_inference.py` | 아니오 (로컬 전용) | 단독 추론·지연 측정 |
| `data` | `scripts/data/*.py` | 아니오 (로컬·DVC 전용) | 전처리, 품질 검증(`outputs/runs/detect/data/valid/`), 메타데이터 |

### 2.3 축 3: 목적(`experiment.objective`) × 변경 대상(`change.target`) × 기법(`change.method`)

`experiment.objective` 허용 값 (8종):

| 값 | 의미 |
|---|---|
| `baseline_train` | 초기 기준선 모델 학습 |
| `baseline_eval` | 사전 학습·기준선 모델 비교 평가 |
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

> [!note] 갱신됨 (2026-12-20)
> 새 실험은 [모델, 데이터셋, 변형과 주요 조건](mlflow-tracking-spec.md#3-experiment-이름-규칙)으로 구분한다.
> 시드와 시각은 개별 실행에 기록한다.
> 기존 통합 실험과 구 평가 실행은 백업 후 운영 DB에서 제거했다.
> 2026-12-11의 분류 표와 아래의 과거 검증 예시에는 이전 이름이 남아 있다.

학습과 평가에서 추적을 켜면 실험 폴더명을 MLflow Experiment로 쓴다.
실험을 검색할 때는 `experiment.type`, `experiment.objective`, `model.role`을 함께 확인한다.
스모크와 단독 추론은 로컬에만 기록한다.

### 3.2 Run 생성 및 상태 수명주기

- **독립 실행 = 개별 Run**:
  - 신규 학습 1회 = `train` Run 1개. 학습 재개(`resume`)만 기존 `mlflow_run_id`에 이어서 기록한다.
  - 모델 1개 × 분할 1개 × 추론·평가·후처리 조건 1세트 = `eval` Run 1개.
- **상태 전이 (`experiment.status`)**:

| 단계 | 로컬 `run.json` 상태 | MLflow Run 상태 | `experiment.status` | 비교 포함 |
|---|---|---|---|---|
| 실행 중 | `running` / `predicting` / `evaluating` | `RUNNING` | `running` | 아니오 |
| 정상 완료 | `completed` | `FINISHED` | `valid` | **예** |
| 예외 실패 | `failed` | `FAILED` | `failed` | 아니오 |
| 중단(SIGTERM 등) | `interrupted` | `KILLED` | `interrupted` | 아니오 |
| 사후 무효 확정 | `completed` + `experiment_status=invalid` | 그대로 유지 | `invalid` | 아니오 |

- 실패·중단·무효 Run은 삭제하지 않는다.
- `invalid` 전환은 사후 결함이 확인됐을 때만 허용한다(예: 평가 `run-008`의 `LibreDFINE eval()` 누락).
  전환 시 기존 지표·param은 바꾸지 않고 Description 끝에 날짜와 사유를 덧붙인다.
- 비교 스크립트(`scripts/eval/compare_models.py`)와 보고서는 `experiment.status = 'valid'`인 Run만 쓴다.

---

## 4. Run Naming Convention

### 4.1 로컬 실행 폴더 및 MLflow Run Name (1:1 일치)

학습과 스모크는 `outputs/runs/detect/train/<실험명>/<실행명>/`에 저장한다.
추론과 평가는 `outputs/runs/detect/valid/<실험명>/<실행명>/`에 저장한다.
학습셋 검수표와 데이터 검사 결과는 각각 `data/train/`과 `data/valid/`에 둔다.
[실험명과 실행명 예시](mlflow-tracking-spec.md#4-run-이름-규칙) · [코드](../../../../src/tracking/layout.py)

- 기존 [ADR-0011](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md)의 실행 번호는 이력 조회에 쓴다.
- 학습 Run ID는 `run_id`, 추론과 평가의 ID는 `id`다.
- MLflow Run ID는 `mlflow_run_id`에 기록한다.
- 재개와 예측 재사용은 같은 실행 경로를 쓴다.

## 5. Tagging Schema와 MLflow 기록 책임

### 5.1 Tagging Schema

모든 신규 Tag는 `namespace.key` 점 표기법으로 통일한다. 값이 없으면 `null` 대신 문자열 `none`을 쓴다.

| 그룹 | Tag | 값 / 설명 | Train | Eval |
|---|---|---|:---:|:---:|
| 분류 | `experiment.type` | `training`, `evaluation` | O | O |
| 분류 | `experiment.objective` | 2.3절 8종 | O | O |
| 분류 | `experiment.status` | `running`, `valid`, `invalid`, `failed`, `interrupted` | O | O |
| 변경 | `change.target` | 2.3절 9종 | O | O |
| 변경 | `change.method` | `snake_case` 기법명 | O | O |
| 변경 | `change.scope` | `single`, `multi` | O | O |
| 변경 | `change.secondary_targets` | 보조 변경 축 쉼표 목록 또는 `none` | O | O |
| 모델 | `model.family` | `configs/train/model/` 이름 (예: `yolo9_p2-s`) | O | O |
| 모델 | `model.id` | 레지스트리 ID (학습 시 `<model>.<seq>`) | O | O |
| 모델 | `model.role` | `initial_baseline`, `finetuned`, `current_best`, `candidate` | O | O |
| 모델 | `model.logged_id` | 연결된 MLflow `LoggedModel` ID (`m-...`) | O | O |
| 데이터 | `dataset.name` | 데이터셋 이름 (예: `detect-person-all-640`) | O | O |
| 데이터 | `dataset.version` | `<dataset.name>@<dataset_hash>` | O | O |
| 데이터 | `dataset.source` | 원본 출처 (예: `101,110`) | O | O |
| 데이터 | `dataset.split_hash` | 분할 구성 SHA-256 앞 12자리 | O | O |
| 평가 | `eval.split` | `val`, `test` | - | O |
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

- **Description (`mlflow.note.content`)**: 학습·평가 모두 아래 4개 제목을 필수로 적는다.
  `## 목적`, `## 가설`, `## 변경 사항`, `## 비교 기준`.

### 5.2 Parameters · Metrics · Tags · Artifacts · Native Entities 책임 구분

| MLflow 영역 | 기록 책임 | 기록하지 않는 것 |
|---|---|---|
| **Datasets (`log_input`)** | 학습·평가 입력 데이터셋 메타데이터(이름, 해시 digest, 경로 URI, `context`) — 6.1절 | 이미지·COCO JSON 원문 복사 |
| **Models (`LoggedModel` · Registry)** | External 모델 개체(`m-...`), 버전, 승격 Alias(`@champion`, `@challenger`, `@baseline-*`), 데이터셋별 평가 지표 연결 — 6.2절 | 불필요한 임시 체크포인트(`last.pt`) |
| **Tags** | Taxonomy 분류, 필터·검색 키, 계보 ID, 상태, Diff 요약, 코드·로컬 역참조, Description | 수치 지표, 긴 JSON, 대용량 리스트 |
| **Parameters** | 재현에 필요한 불변 입력값 — 학습 하이퍼파라미터(`train.*`), 모델·가중치 해시(`model.*`), 추론·평가 프로토콜(`inference.*`, `eval.*`), 실행 환경(`env.*`) | 런타임 결과 지표, 상태값 |
| **Metrics** | 정량 비교 수치 — Train: `train/*`, `val/*`, `lr/*`, `system/*` (step=epoch); Eval: `eval/<split>/*`, `eval/latency/*` (step=0) | 문자열, 해시, 불리언 |
| **Artifacts** | 비교·재현에 필요한 경량 요약·차트·diff — `config.yaml`, `config_diff.json`, `run.json`, `metrics.json`, `latency.json`, `slices.csv`, `curves/`, `qualitative/cases.csv` (Train: `train_config.yaml`, `metrics.jsonl`, 선택적 `best.pt`) | `predictions.jsonl`, `matches.jsonl`, `per_image.csv`, `qualitative/*.jpg`, `last.pt`, `execution.log`, `train.log` (제안 4A) |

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
| 평가 Run (`test`) | `<dataset>:test` | `testing` | `test-101`·`test-110`은 `tags`에 출처 기록 |

- **저장 비용**: SQLite `datasets`·`inputs`·`input_tags` 테이블에 메타데이터 행만 추가된다. 이미지와 COCO JSON은 복사하지 않는다.
- **UI 효과**: `Runs` 기본 표의 **Datasets** 열에 데이터셋 칩이 바로 표시되며, 클릭 시 동일 데이터셋을 쓴 모든 Run을 필터링한다.

### 6.2 Model 네이티브 기록 (`create_external_model` + `log_metrics` + `Model Registry`)

기준 가중치는 `weights/baseline/v1/`에서 읽는다.
학습 가중치는 [모델 레지스트리](../../../../configs/eval/models.yaml)의 `weights` 경로에서 읽는다.
기준선 학습 5개는 `outputs/runs/detect/train/<실험명>/<실행명>/checkpoints/best-epoch-0050.pt`다.
학습을 연장하면 `weights/best.pt`가 바뀌므로, 연장 전에 복사한 사본을 쓴다.
`mlflow.create_external_model`은 가중치 파일을 복사하지 않고 모델과 지표를 연결한다.
[학습 추적 설정](../../../../configs/train/tracking/mlflow.yaml)의 `register_model` 기본값은 `false`다.
Model Registry에 버전을 등록하려면 이 옵션을 켠다.

| 계층 | MLflow 3.18.0 API (실증 완료) | 기록 시점과 동작 | UI 표시 위치 |
|---|---|---|---|
| **External LoggedModel** | `mlflow.create_external_model(name, source_run_id, model_type="object-detection", params, tags, experiment_id)` | 학습 완료 시(학습 가중치, `person-detection/train`) 또는 사전 학습 모델 첫 등록 시(`person-detection/eval`) 1개 생성. `.pt` 복사 없음 | Experiment **Models** 탭, `Runs` 표의 **Models** 열 |
| **교차 Experiment 평가 연결** | `mlflow.log_input(model=LoggedModelInput(model_id=lm_id))` + `mlflow.log_metrics(metrics, step=0, model_id=lm_id, dataset=ds)` | `person-detection/eval`의 평가 Run이 `person-detection/train`에 생성된 `LoggedModel` ID에 `val`·`test` 지표를 직접 부착 (`lab` 교차 Experiment 통과 확인) | **Models** 탭에서 모델별 × 데이터셋별(`val`/`test`) 지표 자동 비교 |
| **Model Registry** | `mlflow.register_model(f"models:/{lm.model_id}", "person-detector")` + `MlflowClient.set_registered_model_alias("person-detector", alias, version)` | 공식 모델(기준 가중치·후보 모델·기준 모델)만 버전 등록. 가중치 복사 없이 `models:/<model_id>` URI로 등록 | 상단 전역 **Models** 탭 (`person-detector`) |

- **`LoggedModel` 이름 제약 (MLflow 3.18.0 검증)**:
  - `/`, `:`, `.`, `%`, `"`, `'` 문자는 금지된다(`yolo9_p2-s.run-008` 불가).
  - 표준 형식: `<model_family>__<seq>` (예: `yolo9_p2-s__run-008`, `yolo9-s__pretrained`).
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

## 7. Logging Architecture & Log Storage Policy

기존 인프라(로컬 디스크 + SQLite MLflow + DVC)를 유지한다. 새 로그 서버나 데이터베이스는 도입하지 않는다.

### 7.1 로그 계층 구조

```mermaid
flowchart TD
    DATA["Dataset Layer\ndata/processed/ + DVC\noutputs/runs/detect/data/valid/ + metadata/"]
    INF["Inference Layer\noutputs/runs/detect/valid/실험명/실행명/\n(Local Only)"]
    TR["Training Layer\noutputs/runs/detect/train/실험명/실행명/\nlogs/, metrics/, checkpoints/"]
    EV["Evaluation Layer\noutputs/runs/detect/valid/실험명/실행명/\nevaluation/predictions.json, matches.jsonl, qualitative/"]
    ML_TR["MLflow 학습 실험\nMetrics, Params, Tags, Datasets, LoggedModel, config_diff"]
    ML_EV["MLflow 평가 실험\nMetrics, Params, Tags, Datasets, LoggedModel, slices, curves"]
    REG["MLflow Model Registry\nperson-detector (@champion, @challenger)"]

    DATA -. "MetaDataset + log_input" .-> ML_TR & ML_EV
    DATA -. "dataset.version, split_hash" .-> TR & EV & INF
    TR -- "레지스트리의 가중치 경로 + train.run_id" --> EV
    TR -- "요약 지표·설정·LoggedModel" --> ML_TR
    EV -- "요약 지표·설정·차트" --> ML_EV
    ML_TR -. "train.run_id / LoggedModel" .-> ML_EV
    ML_TR & ML_EV -- "공식 모델 승격·등록" --> REG
```

### 7.2 6종 로그별 Source of Truth 및 중복 방지 정책

[실험 색인](../../../../scripts/eval/index_runs.py)은 실제 파일 경로를 기록한다.

| 경로 | 내용 |
|---|---|
| `.hydra/` | 최종 설정과 덮어쓴 인자 |
| `metadata/` | 실행 정보, 코드 환경과 데이터 출처 |
| `logs/` | 학습기, 추론, 평가, 실행 제어 로그 |
| `metrics/` | 학습과 분할별 지표 |
| `checkpoints/` | 최고, 마지막, 에폭별 가중치 |
| `evaluation/` | 예측, 판정과 정량 평가 결과 |
| `artifacts/figures/` | 학습·검증 곡선 또는 평가 그림 |
| `profiling/` | 지연 시간 또는 이관한 자원 측정값 |

## 8. Experiment Lineage Structure

아래는 기준 모델과 후보 모델을 지정한 경우의 예시다.
그림의 T와 E는 학습과 평가를 구분하기 위한 약호다.
태그에는 해당 실행의 ID를 쓴다. 현재 기준 모델은 미지정이다.

```mermaid
flowchart LR
    DS["Dataset Version\ndetect-person-all-640@hash\n(MetaDataset log_input)"]
    PRE["Eval: 기준 가중치\nE001 (P2 init, val)\ntrain.run_id=none"]
    TR1["Train: Baseline\nT003 (yolo9_p2-s)\nperson-detection/train"]
    LM1["External LoggedModel + Registry\nperson-detector v1\n@champion"]
    EV1["Eval: Current Best\nE002 (val, current_best)\ntrain.run_id=T003\nbaseline.run_id=E001"]
    TR2["Train: Candidate\nT008 (imgsz=960)\nbaseline.run_id=T003"]
    LM2["External LoggedModel + Registry\nperson-detector v2\n@challenger"]
    EV2["Eval: Candidate\nE021 (val, candidate)\ntrain.run_id=T008\nbaseline.run_id=E002\ncurrent_best.run_id=E002"]
    TST["Eval: Final Test (1회)\nE023 (test)\ntrain.run_id=T008\nbaseline.run_id=E016"]

    DS --> PRE & TR1 & TR2
    TR1 --> LM1
    LM1 --> EV1
    PRE -- "baseline.run_id" --> EV1
    TR1 -. "baseline.run_id / source.run_id" .-> TR2
    TR2 --> LM2
    LM2 --> EV2 & TST
    EV1 -- "baseline & current_best" --> EV2
```

### 8.1 모델 역할별 참조 규칙

| 모델 역할 (`model.role`) | `train.run_id` | `baseline.run_id` | `current_best.run_id` | Registry Alias |
|---|---|---|---|---|
| `initial_baseline` | `none` (P2도 동일) | `none` | 현재 `current_best` 또는 `none` | `@baseline-<family>` |
| `finetuned` | 해당 학습 Run ID | 기준 가중치 평가 Run ID | 현재 `current_best` 또는 `none` | (선택) |
| `current_best` | 해당 학습 Run ID | 이전 기준 평가 Run ID | 자신 이전의 `current_best` 또는 `none` | `@champion` |
| `candidate` | 해당 학습 Run ID | 실험 대조군 평가 Run ID | 현재 `current_best` 평가 Run ID | `@challenger` |

- **대표 조회 쿼리 (MLflow UI)**:
  - 특정 변경 대상 실험만 보기: ``tags.`change.target` = 'augmentation' AND tags.`experiment.status` = 'valid'``
  - 특정 학습 Run의 모든 평가 Run 찾기 (`person-detection/eval`): ``tags.`train.run_id` = '<학습 Run ID>'``
  - 기준 모델 대비 후보 비교 (`person-detection/eval`): ``tags.`current_best.run_id` = '<best Run ID>' AND tags.`eval.split` = 'val'``

---

## 9. Configuration Diff Specification

학습과 평가는 `tracking.common.record_config_diff`를 호출한다.
`tracking.config_diff`가 기준 Run과의 설정 차이를 계산한다.

### 9.1 기준 설정 로드 순서

1. `baseline.run_id`가 `none`이면 diff를 비운다(`change_count=0`, `diff.has_changes=false`).
2. `baseline.run_id`로 MLflow에서 기준 Run 메타데이터(`local.run_dir` 또는 `run_dir` tag)를 읽는다.
3. 로컬 `<baseline_run_dir>/config.yaml`이 있으면 먼저 읽는다. 없으면 MLflow 아티팩트 `config.yaml`을 내려받아 읽는다.
4. 둘 다 읽을 수 없으면 경고 로그를 남기고 `status="baseline_config_unavailable"`로 기록하며 실행은 중단하지 않는다.

### 9.2 비교 규칙과 무시 키

중첩 딕셔너리를 점 표기법(`train.imgsz`, `inference.iou`)으로 평탄화해 키 단위로 비교한다.

- **비교 무시 키 (`IGNORED_KEYS`)**:
  `name`, `resume`, `run_dir`, `output_root`, `project`, `log_level`, `log_levels`, `tracking.uri`, `tracking.description`, `tracking.baseline_run_id`, `tracking.current_best_run_id`.
- 학습 Run은 `config.yaml` 전체(무시 키 제외)를 비교한다.
- 평가 Run은 평가 `config.yaml`을 비교하며, `train.run_id`가 기준과 다르면 `train_config_diff` 섹션에 연결된 학습 Run 간 설정 차이도 요약해 넣는다.

### 9.3 파일 형식 (`<run_dir>/config_diff.json`)

```json
{
  "schema_version": 1,
  "status": "ok",
  "baseline_run_id": "a261d5b81f5e4f389b8562438c7475d3",
  "baseline_run_name": "run-003",
  "ignored_keys": [
    "name",
    "resume",
    "tracking.description",
    "tracking.baseline_run_id"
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

- MLflow 반영: `<run_dir>/config_diff.json`을 아티팩트로 업로드하고, `diff.has_changes`, `diff.count`, `diff.summary`(최대 200자) tag를 함께 기록한다.

---

## 10. 호환성 기준, 구현 계획, 확정 대기 항목

### 10.1 기존 기록 호환성

- 아래 내용은 2026-12-11 이관 작업의 기록이다. 2026-12-20에 구 통합 실험 26건은 백업 후 운영 DB에서 제거했다.
- [ADR-0011](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md#결정)에 따라 학습 5건과 평가 19건을 새 경로로 옮겼다.
  비교 폴더와 데이터 검증 결과 1건도 옮겼다.
- 로컬 `run.json`과 모델 레지스트리의 경로를 맞췄다.
  새 두 실험의 표시 이름과 경로 태그도 동기화했다.
- 기존 기록을 읽을 때는 이전 번호와 새 전체 실행명을 구분한다.

### 10.2 구현 단계

| 단계 | 작업 내용 | 주요 대상 파일 |
|---|---|---|
| 1 | ADR-0009 승인, ADR-0006 `대체됨` 전환, 규격 문서 갱신 | `docs/wiki/specs/adr/adr-0009-*.md`, `docs/wiki/specs/adr/adr-0006-*.md`, `docs/wiki/specs/tracking/mlflow-tracking-spec.md`, `training-logging-design.md`, `eval-inference-architecture.md` |
| 2 | 공용 Diff·명명·접두사 시퀀스 구현 | `src/tracking/config_diff.py`, `src/tracking/rundir.py` |
| 3 | Train·Eval·Infer 설정 및 MLflow 네이티브 Dataset·Model·추적 코드 반영 | `configs/train/tracking/mlflow.yaml`, `configs/train/experiment/smoke.yaml`, `configs/eval/{evaluate,models}.yaml`, `configs/infer/inference.yaml`, `src/tracking/`, `src/train/pipeline.py`, `src/eval/{pipeline,registry,inputs,comparison}.py` |
| 4 | 단위·호환성·MLflow SQLite 분리·Dataset/Model 기록 테스트 추가 및 `pytest`·`ruff` 검증 | `tests/src/tracking/`, `tests/src/train/`, `tests/src/eval/` |

### 10.3 검증 기준 (Definition of Done)

- 이관 당시에는 학습과 평가용 실험을 구분했다. 현재는 4절을 따른다.
- 스모크 학습과 단독 추론은 로컬에만 기록된다.
- MLflow에서 데이터셋과 LoggedModel 연결을 확인한다. 버전을 등록한 경우에는 `person-detector`도 확인한다.
- 9종 `change.target`과 `experiment.objective`, `experiment.status=valid` 조합으로 MLflow 필터링이 동작한다.
- 평가 Run에서 `train.run_id`, `baseline.run_id`, `current_best.run_id`, `model.logged_id`가 정확히 연결된다.
- 기준 Run 대비 변경된 설정이 `config_diff.json`과 `diff.summary` tag에 자동 기록된다.
- 실패·무효 Run이 보존되면서 `compare_runs`와 기본 비교 필터에서 제외된다.
- 이전 실행 기록과 새 실행 기록의 비교를 검증한다. 중단한 학습의 재개도 확인한다.

### 10.4 확정된 결정 항목 (2026-12-11 사용자 승인)

> [!note] 갱신됨
> 아래 표에는 최초 승인 내용을 남긴다.
> 2A와 3A의 경로·이름 규칙은 [ADR-0011](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md)로 바뀌었다.
> 새 실행에는 4절을 적용한다.

| # | 항목 | 확정 선택 | 요약 |
|---|---|---|---|
| 1 | MLflow Experiment 분리 | **1B** | `person-detection/train`, `person-detection/eval` 2개만 운영(`smoke`는 MLflow 기록 금지) |
| 2 | 로컬 실행 폴더 접두사·루트 | **2A** | 기존 루트 유지 + 접두사 분리(`outputs/runs/detect/tr-NNN`, `outputs/eval/ev-NNN`, `outputs/infer/inf-NNN`, `outputs/smoke/sm-NNN`) |
| 3 | MLflow Run Name 상세도 | **3A** | `<seq>__<model>__<change.target>-<change.method>__<ds_short>` / `<seq>__<split>__<model_short>__<role_short>__<change.method>` |
| 4 | 평가 아티팩트 경량화 | **4A** | `per_image.csv`·`qualitative/*.jpg`·`predictions.jsonl`·`matches.jsonl`은 로컬 SoT + SHA-256만 기록(MLflow 요약만 업로드) |
| 5 | Dataset 네이티브 기록 | **5A** | 학습·평가 시 `MetaDataset` + `mlflow.log_input()` 필수 호출(파일 복사 없음) |
| 6 | Model 네이티브 기록 | **6A** | `create_external_model` + 평가 `log_metrics(model_id, dataset)` 교차 연결 + 공식 모델 `Model Registry`(`person-detector`, `@champion`/`@challenger`/`@baseline-*`) 등록 |

관련 페이지: [ADR-0009](../adr/adr-0009-experiment-classification-and-log-separation.md), [mlflow-tracking-spec](mlflow-tracking-spec.md), [training-logging-design](../training/training-logging-design.md), [eval-inference-architecture](../evaluation/eval-inference-architecture.md)
