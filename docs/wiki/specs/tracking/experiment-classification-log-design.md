---
type: spec
version: "0.6.9"
tags: [mlflow, logging, taxonomy, lineage, config-diff, dataset-tracking, model-registry, architecture]
phase: [2]
sources: ["wiki/specs/adr/adr-0012-experiment-and-run-identity.md", "wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/specs/training/training-logging-design.md", "wiki/specs/evaluation/eval-inference-architecture.md", "wiki/specs/evaluation/evaluation-protocol.md", "wiki/specs/adr/adr-0004-short-run-dataset-names.md", "wiki/specs/adr/adr-0005-processed-dataset-names.md", "wiki/specs/adr/adr-0006-mlflow-experiment-names.md", "wiki/specs/adr/adr-0009-experiment-classification-and-log-separation.md", "wiki/specs/adr/adr-0010-local-folder-matches-mlflow-run-name.md", "wiki/specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md", "wiki/GLOSSARY.md"]
created: 2026-12-11
updated: 2026-12-21
---

# 실험 분류 및 로그 계층 분리 설계

평가 결과에서 원본 학습과 가중치를 찾으려면 [실행 연결 예시](#8-experiment-lineage-structure)를 본다.
두 실행의 조건이 달라졌다면 [설정 차이](#9-configuration-diff-specification)를 확인한다.
[실험과 실행](../../GLOSSARY.md#학습과-실험-기록)의 구분은 3절, 실행명은 4절에서 다룬다.
6절은 MLflow 3.18.0의 Datasets와 Models(`LoggedModel`, `Model Registry`) 연동을 설명한다.

> [!note] 갱신됨 (2026-12-20)
> 1절과 10절의 초기 설계는 당시의 진단과 도입 이력이다.
> 현재 [실험명과 실행명](mlflow-tracking-spec.md#3-experiment-이름-규칙)은 데이터셋·연구 목적과 시각으로 구분한다.
> [실행 연결 예시](#8-experiment-lineage-structure)는 v2 검증 기준이다.

> [!note] 승인본 (`0.1.0`, 2026-12-11)
> 사용자가 결정 항목 6건(`1B, 2A, 3A, 4A, 5A, 6A`)을 확정하고 [ADR-0009](../adr/adr-0009-experiment-classification-and-log-separation.md)를 승인했다.
> `smoke`는 로컬 전용이며 MLflow 기록을 금지한다(`1B`).

## 1. 목표와 현재 구조 진단

### 1.1 목표

다음은 2026-12-11에 세운 목표다. 기존 실행 정리 결과는 [3.1절](#31-experiment-생성분리-기준)에 있다.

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

[실행 종류](../../../../src/tracking/layout.py)는 로컬 `run.json`의 `kind`로 구분한다.
MLflow의 `experiment.type`은 학습·평가 분류 태그다.

| `kind` | 실행 스크립트 | MLflow 기본 기록 | 역할 |
|---|---|---|---|
| `train` | `scripts/train/run_training.py` | `experiment.type=training` | 학습·재개 |
| `eval` | `scripts/eval/evaluate.py` | `experiment.type=evaluation` | 가중치 한 개의 추론과 평가 |
| `compare` | `scripts/eval/compare_models.py` | `kind=compare` | 두 평가 실행의 변화량 |
| `smoke` | `scripts/train/run_training.py experiment=smoke` | 없음 | 1에폭 동작 확인 |
| `infer` | `scripts/infer/run_inference.py` | 없음 | 단독 추론·지연 측정 |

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

> [!note] 갱신됨 (2026-12-20)
> 새 실험은 [데이터셋과 연구 목적](mlflow-tracking-spec.md#3-experiment-이름-규칙)으로 구분한다.
> 시드와 시각은 개별 실행에 기록한다.
> 기존 통합 실험과 구 평가 실행을 운영 DB에서 제거했다. [이관용 백업도 정리했다](../../../../README.md#이전-기록-복구).
> 2026-12-11의 분류 표와 아래의 과거 검증 예시에는 이전 이름이 남아 있다.

현재 식별 기준은 [ADR-0012](../adr/adr-0012-experiment-and-run-identity.md)에 기록했다.

| 항목 | 2026-12-11의 결정 기록 | 현재 구현 |
|---|---|---|
| 실험 그룹 | [ADR-0009](../adr/adr-0009-experiment-classification-and-log-separation.md#결정)의 학습·평가 두 실험 | [데이터셋과 연구 목적](mlflow-tracking-spec.md#3-experiment-이름-규칙)으로 구분한다 |
| 실행 폴더 | [ADR-0011](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md#결정)의 유형별 폴더와 순번 | [시각별 폴더](../../../../src/tracking/layout.py) 아래 `run.json`의 `kind`로 유형을 확인한다 |
| 데이터 검사 | ADR-0011의 `outputs/runs/detect/valid/` | [검증 설정](../../../../configs/prep/validate_dataset.yaml)은 `outputs/data/val/`에 기록한다 |

스모크의 로컬 기록과 실행 폴더명·MLflow Run Name의 일치 원칙은 현재도 적용한다.

MLflow Experiment는 여러 실행을 묶는다. 개별 실행의 이름은 실행 폴더명과 같다.
실험을 검색할 때는 `experiment.type`, `experiment.objective`, `model.role`을 함께 확인한다.
스모크와 단독 추론은 로컬에만 기록한다.

### 3.2 Run 생성 및 상태 수명주기

| 작업 | 실행을 구분하는 기준 |
|---|---|
| 새 학습 | 학습 한 번에 `train` 실행 한 건을 만든다 |
| 기존 학습 재개 | 원래 실행에 시도를 추가한다. MLflow를 썼다면 기존 `mlflow.run_id`를 유지한다 |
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

실행 폴더와 MLflow 실행명은 같은 한국 시각이다. [실행명 규칙](mlflow-tracking-spec.md#4-run-이름-규칙)을 따른다.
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
| **Datasets (`log_input`)** | 학습·평가 입력 데이터셋 메타데이터(이름, 해시 digest, 경로 URI, `context`) — 6.1절 | 이미지·COCO JSON 원문 복사 |
| **Models (`LoggedModel` · Registry)** | External 모델 개체(`m-...`), 버전, 승격 Alias(`@champion`, `@challenger`, `@baseline-*`), 데이터셋별 평가 지표 연결 — 6.2절 | 불필요한 임시 체크포인트(`last.pt`) |
| **Tags** | Taxonomy 분류, 필터·검색 키, 계보 ID, 상태, Diff 요약, 코드·로컬 역참조, Description | 수치 지표, 긴 JSON, 대용량 리스트 |
| **Parameters** | 재현에 필요한 불변 입력값 — 학습 하이퍼파라미터(`epochs`, `batch` 등), 모델·가중치 해시(`model.*`), 추론·평가 프로토콜(`inference.*`, `eval.*`), 실행 환경(`env.*`) | 런타임 결과 지표, 상태값 |
| **Metrics** | 에폭별 `train/*`, `val/*`, `lr/*`와 별도 수집한 `system/*`. 평가는 `eval/<split>/*`와 `eval/latency/*`, 비교는 `delta/*` | 문자열, 해시, 불리언 |
| **Artifacts** | [학습 설정·진행 이력·최고점](mlflow-tracking-spec.md#53-artifacts), [평가 요약·차트·사례 표](mlflow-tracking-spec.md#77-artifacts), 비교 요약 `metrics.json` | `predictions.json`, `matches.jsonl`, `per_image.csv`, `comparison.csv`, `last.pt`, `log.txt` |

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
기준선 학습 5개는 `outputs/runs/detect/<timestamp>/weights/best-epoch-0050.pt`다.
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

## 7. Logging Architecture & Log Storage Policy

기존 인프라(로컬 디스크 + SQLite MLflow + DVC)를 유지한다. 새 로그 서버나 데이터베이스는 도입하지 않는다.

### 7.1 로그 계층 구조

모든 실행을 `outputs/runs/<task>/YYYY-MM-DD-HH-MM-SS-ffffff/`에 둔다.
`Asia/Seoul`의 시작 시각을 사용하고, 같은 경로가 있으면 다음 마이크로초를 확보한다.
과거 기록에는 초까지만 있어 `000000`을 붙이고 `time_precision=seconds`로 표시했다.
기본 실험명은 `<데이터셋>_<연구 목적>`이다. `experiment_name`으로 직접 지정할 수 있다.
실험명은 `run.json`과 MLflow에서 확인한다. 로컬 UUID는 `run_id`, MLflow ID는 `mlflow.run_id`다.

| 실행 종류 | 저장 내용 |
|---|---|
| `train` | `progress.json`에 에폭당 한 줄의 JSON으로 `train_*`와 실제 검증 에폭의 `val_*`를 기록한다. 가중치는 `weights/`에 둔다. |
| `eval` | `metrics.json` 한 개와 `predictions.json`, `matches.jsonl`, 이미지·조건별 CSV와 그래프를 저장한다. |
| `infer` | `predictions.json`에 예측을 저장한다. 이 예측을 평가할 때는 새 실행을 만들고 `source_prediction_run_id`를 남긴다. |
| `compare` | 두 평가를 참조한다. `metrics.json`과 `comparison.csv`에 변화량을 남긴다. |
| `smoke` | 검증용 학습 실행으로 분류한다. MLflow에 등록하지 않는다. |

설정은 `.hydra/`, 상태·출처는 `run.json`, 실행 로그는 `log.txt`에서 읽는다.
`kind`는 실행의 목적이고 `splits`는 실제 데이터 분할이다. 학습 중 검증을 위한 별도 실행은 없다.
학습 재개는 원래 실행과 ID를 유지한다. 실행 목록 `experiments.csv`는 자동 갱신하고
`EXPERIMENTS.md`는 연구자가 직접 편집한다.

### 7.2 기록 책임

학습 데이터 검수표는 `outputs/data/train/`, 데이터 품질 보고서는 `outputs/data/val/`에 보존한다.
DVC에서 입력 버전을 확인하고 MLflow에서 지표를 비교한다.
FiftyOne은 대상 데이터와 일치하는 완료된 평가의 `matches.jsonl`을 사용한다.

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
  - 특정 학습 Run의 모든 평가 Run 찾기 (`<dataset>_baseline-eval`): ``tags.`train.run_id` = '<학습 Run ID>'``
  - 기준 모델 대비 후보 비교 (`<dataset>_baseline-eval`): ``tags.`current_best.run_id` = '<best Run ID>' AND tags.`eval.split` = 'val'``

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

## 10. 호환성 기준, 구현 계획, 확정 대기 항목

### 10.1 기존 기록 호환성

- 아래 내용은 2026-12-11 이관 작업의 기록이다. 2026-12-20에 구 통합 실험 26건은 백업 후 운영 DB에서 제거했다.
- [ADR-0011](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md#결정)에 따라 학습 5건과 평가 19건을 새 경로로 옮겼다.
  비교 폴더와 데이터 검증 결과 1건도 옮겼다.
- 로컬 `run.json`과 모델 레지스트리의 경로를 맞췄다.
  새 두 실험의 표시 이름과 경로 태그도 동기화했다.
- 기존 기록을 읽을 때는 이전 번호와 새 전체 실행명을 구분한다.

### 10.2 구현 단계

아래는 2026-12-11 당시의 도입 순서다. 실행 접두사와 번호는 현재 사용하지 않는다.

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
- 기준 Run 대비 변경된 설정이 로컬 `.hydra/config_diff.json`과 `diff.summary` tag에 자동 기록된다.
- 실패·무효 Run이 보존되면서 `compare_runs`와 기본 비교 필터에서 제외된다.
- 이전 실행 기록과 새 실행 기록의 비교를 검증한다. 중단한 학습의 재개도 확인한다.

### 10.4 확정된 결정 항목 (2026-12-11 사용자 승인)

> [!note] 갱신됨
> 아래 표에는 최초 승인 내용을 남긴다.
> 2A와 3A의 경로·이름 규칙은 [ADR-0011](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md)로 바뀌었다.
> 2026-12-21에 [ADR-0012](../adr/adr-0012-experiment-and-run-identity.md)가 ADR-0009와 ADR-0011을 대체했다.
> 현재 동작과 당시 결정의 차이는 [3.1절](#31-experiment-생성분리-기준)을 참조한다.

| # | 항목 | 확정 선택 | 요약 |
|---|---|---|---|
| 1 | MLflow Experiment 분리 | **1B** | `person-detection/train`, `person-detection/eval` 2개만 운영(`smoke`는 MLflow 기록 금지) |
| 2 | 로컬 실행 폴더 접두사·루트 | **2A** | 기존 루트 유지 + 접두사 분리(`outputs/runs/detect/tr-NNN`, `outputs/eval/ev-NNN`, `outputs/infer/inf-NNN`, `outputs/smoke/sm-NNN`) |
| 3 | MLflow Run Name 상세도 | **3A** | `<seq>__<model>__<change.target>-<change.method>__<ds_short>` / `<seq>__<split>__<model_short>__<role_short>__<change.method>` |
| 4 | 평가 아티팩트 경량화 | **4A** | `per_image.csv`·`qualitative/*.jpg`·`predictions.json`·`matches.jsonl`은 로컬 SoT + SHA-256만 기록(MLflow 요약만 업로드) |
| 5 | Dataset 네이티브 기록 | **5A** | 학습·평가 시 `MetaDataset` + `mlflow.log_input()` 필수 호출(파일 복사 없음) |
| 6 | Model 네이티브 기록 | **6A** | `create_external_model` + 평가 `log_metrics(model_id, dataset)` 교차 연결 + 공식 모델 `Model Registry`(`person-detector`, `@champion`/`@challenger`/`@baseline-*`) 등록 |

관련 페이지: [ADR-0009](../adr/adr-0009-experiment-classification-and-log-separation.md), [mlflow-tracking-spec](mlflow-tracking-spec.md), [training-logging-design](../training/training-logging-design.md), [eval-inference-architecture](../evaluation/eval-inference-architecture.md)
