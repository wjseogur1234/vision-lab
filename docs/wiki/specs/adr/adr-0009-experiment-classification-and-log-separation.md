---
type: adr
version: "0.1.3"
status: 대체됨
superseded_by: adr-0012-experiment-and-run-identity.md
tags: [mlflow, logging, run-naming, experiment-tracking]
phase: [2]
sources: ["wiki/specs/tracking/experiment-classification-log-design.md", "wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/specs/adr/adr-0004-short-run-dataset-names.md", "wiki/specs/adr/adr-0005-processed-dataset-names.md", "wiki/specs/adr/adr-0006-mlflow-experiment-names.md"]
created: 2026-12-11
updated: 2026-12-21
---

# ADR-0009 실험 분류 기준과 학습·평가 로그 계층 분리

## 상태

대체됨 (2026-12-21). [ADR-0012](adr-0012-experiment-and-run-identity.md)의 실험 그룹과 실행 식별 기준을 따른다.

최초 승인 (2026-12-11, 사용자 확정: `1B, 2A, 3A, 4A, 5A, 6A`). [ADR-0006](adr-0006-mlflow-experiment-names.md)과 [ADR-0004](adr-0004-short-run-dataset-names.md)·[ADR-0005](adr-0005-processed-dataset-names.md)의 실행명·MLflow Experiment 규칙을 대체한다.

## 맥락

- 현재 MLflow 서버(`outputs/mlflow/mlflow.db`)의 `person-detection`(ID `1`) 하나에 학습 7건(`run-001`~`run-007`)과 평가 19건(`run-001`~`run-019`) 총 26건이 함께 기록돼 있다.
- 학습과 평가는 지표 스키마(epoch 손실·곡선 vs 단일 스냅샷 AP·P/R/F1·지연)와 아티팩트 성격이 다르다.
  같은 Experiment에 섞으면 UI 표에 빈 열이 늘어나고 비교가 어렵다.
- 로컬 폴더 규칙(`run-NNN`)을 MLflow Run Name에 그대로 써서 `run-001`~`run-007` 이름이 학습과 평가에 중복된다.
  목록만 보고 실행 성격, 모델, 분할, 변경 대상을 알 수 없다.
- 현행 `change.target`(6종)은 `Dataset`, `Preprocessing`, `Augmentation`, `Architecture`, `Fine-tuning`, `Hyperparameter`를 구분하지 못한다.
- 모델과 데이터셋을 일반 Tag와 `log_artifact("best.pt")`로만 기록해 `outputs/mlflow/mlflow.db`의 `registered_models`, `logged_models`, `datasets`, `inputs`가 모두 0건이다.
  MLflow 3.18.0 UI의 **Models** 탭과 `Runs` 기본 표의 **Datasets**·**Models** 열이 전부 비어 있다.
- 비교 기준 대비 설정 차이(Configuration Diff)를 자동 기록하는 구조가 없다.
- 자세한 분석과 전체 스키마는 [experiment-classification-log-design](../tracking/experiment-classification-log-design.md)에 있다.

## 선택지

| 선택지 | 장점 | 단점 |
|---|---|---|
| A. 현행 유지 (`person-detection` 단일 Experiment + `run-NNN` + tag 필터) | 코드·문서 변경이 없다 | UI에서 학습·평가 표가 섞이고 `run-NNN` 이름이 충돌한다. 매번 tag 필터를 입력해야 한다 |
| B. 가설·변경 대상별 Experiment 분리 (예: `person-detection/aug`, `person-detection/imgsz960`) | 주제별 목록이 짧아진다 | 같은 연구 문제의 실험이 여러 Experiment로 흩어져 한 표에서 비교할 수 없다 |
| C. **연구 문제 × 실행 성격 Experiment 분리 + 접두사 폴더명·구조화 MLflow Run Name + 9축 Taxonomy·Config Diff** (제안) | 학습·평가·스모크 표가 깔끔히 분리되면서, 같은 연구 문제의 모든 개선 실험을 한 Experiment에서 비교한다. 목록에서 모델·분할·변경 대상을 즉시 식별한다 | 기존 `person-detection`은 Legacy 읽기 전용으로 남기고 신규 규칙을 적용해야 한다 |

## 결정

프로젝트 사용자가 2026-12-11에 선택지 C(`1B, 2A, 3A, 4A, 5A, 6A`)를 승인했다.

1. **MLflow Experiment 분리 (`1B`)**: 연구 문제 × 실행 성격으로 2개만 운영한다.
   - `person-detection/train`, `person-detection/eval`.
   - `smoke` 실행은 로컬(`outputs/smoke/sm-NNN/`) 전용으로 제한하며 MLflow 기록을 금지한다.
   - 모든 신규 Experiment에 MLflow 3 공식 태그 `mlflow.experimentKind=custom_model_development`를 설정한다.
   - 같은 연구 문제 안에서 데이터셋·모델·증강·하이퍼파라미터·후처리 변경마다 새 Experiment를 만들지 않는다.
   - 기존 `person-detection` Experiment(26개 Run)는 수정·삭제하지 않고 Legacy 읽기 전용으로 보존한다.
2. **로컬 폴더명과 MLflow Run Name 분리 (`2A`, `3A`)**:
   - 로컬 실행 폴더는 기존 루트를 유지하고 짧은 접두사 시퀀스를 쓴다: `outputs/runs/detect/tr-NNN/`, `outputs/eval/ev-NNN/`, `outputs/infer/inf-NNN/`, `outputs/smoke/sm-NNN/`.
   - MLflow Run Name은 UI 식별용 구조화 이름을 쓴다.
     - Train: `<seq>__<model>__<change.target>-<change.method>__<ds_short>`
     - Eval: `<seq>__<split>__<model_short>__<role_short>__<change.method>`
3. **Taxonomy·계보·Config Diff 표준화**:
   - `change.target`을 9종(`none`, `dataset`, `preprocessing`, `augmentation`, `architecture`, `finetuning`, `hyperparameter`, `postprocess`, `evaluation`)으로 확장한다.
   - `train.run_id`, `baseline.run_id`, `current_best.run_id`, `source.run_id`로 계보를 연결한다.
   - 비교 기준 대비 설정 차이를 `<run_dir>/config_diff.json`과 `diff.*` tag에 자동 기록한다.
4. **Source of Truth 분리 및 중복 최소화 (`4A`)**:
   - 대용량 원시 파일(`predictions.jsonl`, `matches.jsonl`, `per_image.csv`, `qualitative/*.jpg`, `last.pt`, `execution.log`, `train.log`)은 로컬을 SoT로 두고 MLflow에 중복 업로드하지 않는다.
5. **MLflow 3.18.0 네이티브 Dataset · Model 연동 (`5A`, `6A`, `lab` 실증 완료)**:
   - Dataset은 `MetaDataset` + `mlflow.log_input()`으로 메타데이터만 등록해 파일 복사 없이 **Datasets** 열에 노출한다.
   - Model은 `mlflow.create_external_model()`로 이진 복사 없는 External `LoggedModel`(이름 `<model_family>__<seq>`, 점 `.` 금지)을 만들고, 평가 Run에서 `mlflow.log_metrics(..., model_id=..., dataset=...)`로 교차 Experiment 지표를 연결한다.
   - 공식 모델은 `mlflow.register_model("models:/<model_id>", "person-detector")`와 MLflow 3 표준 Alias(`@champion`, `@challenger`, `@baseline-<family>`)로 관리한다.

## 결과

- **얻는 것**:
  - MLflow UI에서 학습과 평가가 분리돼 같은 지표 스키마끼리 바로 비교된다.
  - Run 이름 충돌이 사라지고 목록에서 실험 성격을 즉시 읽는다.
  - 9개 변경 축 필터링, 계보 역추적, 자동 Config Diff로 실험 수가 늘어도 재현성과 추적성을 유지한다.
- **잃는 것과 위험**:
  - 기존 26개 Run(`person-detection`)과 신규 Run(`person-detection/train`, `person-detection/eval`)이 서로 다른 Experiment에 나뉜다.
  - 기존 실행과의 비교는 로컬 `compare_models.py`와 MLflow 계보 ID(`baseline.run_id`, `train.run_id`)로 이어야 한다.
- **승인 후 해야 할 일**:
  1. [ADR-0006](adr-0006-mlflow-experiment-names.md) 상태를 `대체됨`으로 바꾸고 이 ADR을 링크한다.
  2. [mlflow-tracking-spec](../tracking/mlflow-tracking-spec.md), [training-logging-design](../training/training-logging-design.md), [eval-inference-architecture](../evaluation/eval-inference-architecture.md)를 갱신한다.
  3. `src/utils/config_diff.py`, `src/train/rundir.py`, `src/train/tracking.py`, `src/eval/tracking.py`, `src/train/session.py`, `src/eval/session.py`, 설정 파일을 구현하고 호환성 테스트를 추가한다.

## 관련

- 대체 대상(승인 시): [ADR-0006 MLflow Experiment를 문제 단위로 명명](adr-0006-mlflow-experiment-names.md), [ADR-0004 짧은 실행·데이터셋 이름과 출처 태그](adr-0004-short-run-dataset-names.md), [ADR-0005 가공 데이터셋의 첫 이름과 반복 생성](adr-0005-processed-dataset-names.md)
- 상세 설계: [experiment-classification-log-design](../tracking/experiment-classification-log-design.md)
- 현행 규격: [mlflow-tracking-spec](../tracking/mlflow-tracking-spec.md), [training-logging-design](../training/training-logging-design.md)
