---
type: adr
version: "0.1.3"
status: 대체됨
superseded_by: adr-0012-experiment-and-run-identity.md
tags: [mlflow, logging, run-naming, outputs]
phase: [2]
sources: ["wiki/specs/adr/adr-0009-experiment-classification-and-log-separation.md", "wiki/specs/adr/adr-0010-local-folder-matches-mlflow-run-name.md", "wiki/specs/tracking/experiment-classification-log-design.md"]
created: 2026-12-11
updated: 2026-12-21
---

# ADR-0011 detect 실행 결과 폴더 통합 및 run 접두사·모델 우선 명명

## 상태

대체됨 (2026-12-21). [ADR-0012](adr-0012-experiment-and-run-identity.md)의 실행 경로와 명명 규칙을 따른다.

최초 승인 (2026-12-11, 사용자 확정). [ADR-0010](adr-0010-local-folder-matches-mlflow-run-name.md)의 폴더 위치·접두사·평가 구간 순서를 대체한다. 로컬 폴더명과 MLflow Run Name의 1:1 일치 원칙은 유지한다.

## 맥락

- [ADR-0009](adr-0009-experiment-classification-and-log-separation.md)·[ADR-0010](adr-0010-local-folder-matches-mlflow-run-name.md)에서는 `outputs/` 최상위에 `eval/`, `infer/`, `smoke/`, `valid/`, `runs/detect/`, `mlflow/`가 흩어져 있었고, 폴더 접두사로 `tr-`, `ev-`, `inf-`, `sm-`을 따로 썼다.
- 태스크별 실행 산출물(`train`, `eval`, `infer`, `smoke`, `valid`)은 `outputs/runs/<task>/` 아래로 모아야 `outputs/mlflow/`와 역할이 분리되고, 추후 다른 비전 태스크(`segment`, `pose` 등)를 추가해도 구조가 일관된다.
- 하위 폴더(`train/`, `eval/`, `infer/`, `smoke/`)가 이미 실행 성격을 나누므로 접두사를 `tr-`/`ev-`/`inf-`/`sm-`으로 나눌 필요가 없으며 `run-`으로 통일하는 편이 단순하다.
- 평가 이름 `ev-NNN__<split>__<model_short>__...`에서는 `<split>`이 `<model_short>`보다 앞에 있어 어떤 모델 평가인지 한눈에 파악하기 어렵다.

## 선택지

| 축 | 선택지 | 비고 |
|---|---|---|
| 폴더 루트 | A. 기존 분산 유지(`outputs/eval/`, `outputs/smoke/`, `outputs/valid/`, `outputs/runs/detect/`) | 태스크 확장 시 `outputs/` 최상위가 복잡해짐 |
| | B. **`outputs/runs/detect/{train,eval,infer,smoke,valid}/` 통합** (선택) | `outputs/mlflow/`만 최상위 유지 |
| 접두사·순서 | A. `tr-`/`ev-` + `<split>__<model_short>` 유지 | 폴더와 접두사 정보 중복, 모델 파악 지연 |
| | B. **`run-NNN` 맨 앞 통일 + `<model_short>`를 `<split>`보다 앞에 배치** (선택) | 실행 순번 유지, 모든 실행에서 모델이 두 번째 구간으로 통일 |

## 결정

2026-12-11에 프로젝트 사용자가 아래 구조를 확정했다.

1. **`outputs/` 디렉터리 계층 통합**
   - `outputs/mlflow/`만 `outputs/` 최상위에 둔다.
   - `detect` 태스크의 모든 실행 결과는 `outputs/runs/detect/` 아래로 모은다.
     - 학습: `outputs/runs/detect/train/`
     - 평가: `outputs/runs/detect/eval/` (모델 비교: `outputs/runs/detect/eval/compare/`)
     - 단독 추론: `outputs/runs/detect/infer/`
     - 스모크 학습: `outputs/runs/detect/smoke/`
     - 데이터 검증: `outputs/runs/detect/valid/<dataset>/`
     - Hydra 스윕: `outputs/runs/detect/sweeps/<timestamp>/`
2. **통합 명명 규칙 (로컬 폴더명 == MLflow Run Name 1:1 일치)**
   - 접두사는 모두 `run-NNN`으로 통일하고, 모든 실행에서 모델 식별자를 두 번째 구간에 둔다.
     - 학습: `run-<NNN>__<model>__<change.target>-<change.method>__<ds_short>`
     - 평가: `run-<NNN>__<model_short>__<split>__<role_short>__<change.method>`
     - 단독 추론: `run-<NNN>__<model_short>__<split>`
     - 스모크: `run-<NNN>__<model>__smoke`
3. **기존 실행 이관 및 동기화**
   - 기존 학습 5개, 평가 19개(`compare/` 포함), 데이터 검증 1개를 `outputs/runs/detect/` 하위 새 경로와 이름으로 이동했다.
   - 각 폴더의 `run.json`, `configs/eval/models.yaml`, MLflow `person-detection/train`·`person-detection/eval`의 Run Name과 `local.run_dir`·`run_dir`·`LoggedModel` 태그를 동기화했다.

## 결과

- **얻는 것**: `outputs/` 최상위가 `mlflow/`와 `runs/` 두 축으로 정리되고, 모든 실행에서 `run-NNN__<model>...` 패턴으로 일관되게 모델을 먼저 읽는다.
- **유의 사항**: 기존 Phase 1·2 보고서와 레거시 MLflow 실험 `person-detection`(ID `1`)의 옛 경로 표기는 과거 이력으로 유지한다.

## 관련

- 대체 대상: [ADR-0010 로컬 실행 폴더명과 MLflow Run Name 1:1 일치](adr-0010-local-folder-matches-mlflow-run-name.md)
- 기반 결정: [ADR-0009 실험 분류 기준과 학습·평가 로그 계층 분리](adr-0009-experiment-classification-and-log-separation.md)
- 설계 문서: [experiment-classification-log-design](../tracking/experiment-classification-log-design.md)
- 규격: [mlflow-tracking-spec](../tracking/mlflow-tracking-spec.md)
