---
type: plan
version: "0.1.1"
status: 진행
tags: [plan, evaluation, inference, roadmap]
phase: [2]
sources: ["wiki/plans/phase_1/baseline/baseline-spec.md", "wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/records/experiments/baseline-comparison-e50.md", "wiki/specs/training/training-architecture.md", "wiki/specs/adr/adr-0002-scripts-by-output-stage.md", "wiki/specs/adr/adr-0004-short-run-dataset-names.md", "wiki/specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md", "wiki/specs/adr/adr-0009-experiment-classification-and-log-separation.md", "wiki/records/experiments/baseline-evaluation-report.md", "wiki/plans/phase_2/evaluation/error-analysis-strategy.md", "wiki/GLOSSARY.md", "wiki/records/experiments/detection-v2-results.md", "wiki/records/datasets/dataset-migration-results.md"]
created: 2026-12-11
updated: 2026-12-29
---

# Phase 2 통합 개발 계획

다음 작업은 **두 모델의 오류 사례를 이미지로 검수하는 것**이다.
[혼합·110 전용 v2 평가](../../../records/experiments/detection-v2-results.md)를 마쳤다.
YOLO9-P2-S와 D-FINE-S가 다르게 판정한 장면을 먼저 본다.
[실행 순서](#3-실행-순서)의 5단계에서 정량 분석과 육안 검수를 구분한다.

2026-12-11에 추론·API와 테스트·평가 계획을 Phase 2로 합쳤다.
구현 범위는 [요구사항](../evaluation/evaluation-spec.md)에서 확인한다.
코드 구조와 API 설계는 [문서 목록](#5-문서-목록)에서 찾는다.

## 1. 목적과 범위

- 기존 모델을 같은 조건으로 평가한다.
- 성능 개선 실험의 근거와 도구를 만든다.
- Phase 1의 50에폭 학습 가중치와 [기준 가중치](../../../GLOSSARY.md#모델-비교)를 비교한다.
- P2의 비교 기준은 학습한 YOLO9-S다. 0에폭 초기화 실험은 과거 기록으로만 남긴다.

| 범위 안 | 범위 밖 |
|---|---|
| 데이터 품질 검증, 메타데이터, 추론, 정량·슬라이스·정성 평가 | 새 학습, 재라벨링 |
| 평가 Run의 MLflow 기록, 학습 Run 연결 | 기존 MLflow Run 수정·삭제 |
| 추론 API 설계 | API 배포, Orin Nano 최적화(TensorRT 등) |
| 오류 분석, 개선 실험 설계 | 개선 실험 실행 |

## 2. 확정한 결정 (2026-12-11 사용자 승인)

> [!note] 갱신됨 (2026-12-29)
> 아래 표는 2026-12-11 승인 당시의 기록이다.
> 새 평가는 [작업과 데이터셋](../../../specs/tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)으로 조회한다.
> [작업 폴더](../../../specs/tracking/mlflow-tracking-spec.md#4-run-이름-규칙)는 `outputs/workspace/detect/<시각>/`이다.
> 2026-12-18에 P2의 비교 기준을 학습한 YOLO9-S로 변경했다.
> [평가 대상](../../../specs/evaluation/evaluation-protocol.md#3-평가-대상)은 구조 5개, 가중치 9개다.

| # | 항목 | 결정 | 자세한 곳 |
|---|---|---|---|
| 1A | Run 이름 | `run-<번호>`를 유지한다(ADR-0004). 평가 결과 루트는 `outputs/eval/`이다. 목적·가설·변경 사항은 MLflow Description과 tag에 쓴다 | [mlflow-tracking-spec 7절](../../../specs/tracking/mlflow-tracking-spec.md#7-평가-run) |
| 2A | MLflow tag | 기존 필수 tag 11개를 유지한다. 확장 tag 9개를 더한다. 기존 Run은 바꾸지 않는다 | [mlflow-tracking-spec 7.3절](../../../specs/tracking/mlflow-tracking-spec.md#73-확장-tags) |
| 3A | 모델 역할 | `initial_baseline`, `finetuned`, `current_best`, `candidate` 4개 | [evaluation-protocol 2절](../../../specs/evaluation/evaluation-protocol.md#2-모델-역할) |
| 4A | 사전 학습 모델 | `person`만 걸러 평가한다. `yolo9_p2-s`의 Initial Baseline은 `yolo9-s`다. 대상은 사전 학습 4종 + fine-tuned 5종이다 | [evaluation-protocol 3절](../../../specs/evaluation/evaluation-protocol.md#3-평가-대상) |
| 5A | val과 test | 개발·분석은 모두 val로 한다. test는 확정한 조건으로 최종 비교에 1회만 쓴다 | [evaluation-protocol 4절](../../../specs/evaluation/evaluation-protocol.md#4-val과-test) |
| 6A | 고정 기준값 | AP는 `conf=0.001`. P/R/F1은 `IoU=0.50, conf=0.25`와 `conf` 0.10~0.90 스윕. 모델별 `best_conf`를 따로 적는다 | [evaluation-protocol 6절](../../../specs/evaluation/evaluation-protocol.md#6-고정-기준값-지표) |
| 7A | 메타데이터 범위 | `manifest.csv`와 COCO 상자에서 기본값을 뽑는다. `data/raw`를 읽을 수 있으면 101 원본 `meta`로 보강한다. 없는 값은 `missing`으로 구분한다 | [metadata-schema](../../../specs/data/metadata-schema.md) |

- 위 표의 최초 결정은 당시 승인된 ADR의 범위에서 정했다.

## 3. 실행 순서

[코드 검토](../../../records/experiments/evaluation-code-review.md)와
[데이터 검사](../../../records/experiments/baseline-evaluation-report.md#2분할-v2-검증-결과)를 먼저 확인한다.
추가 학습 없이 다음 순서로 진행한다.

| 순서 | 작업 | 확인할 결과 |
|---|---|---|
| 1 | 검증셋과 메타데이터 고정 | 혼합·110 전용 v2 각각의 해시와 행 수. 데이터 검사 완료 |
| 2 | 평가 경로 확인 | 같은 예측의 재사용 결과와 이미지별 TP·FP·FN 합계가 일치한다 |
| 3 | 기존 가중치 평가 | 혼합 v2에서 가중치 9개를 같은 조건으로 평가한다. 110 전용 결과는 따로 기록한다 |
| 4 | 실행 간 비교 | 같은 데이터와 평가 조건으로 만든 평가 두 건을 입력한다. B에서 A를 뺀다 |
| 5 | 조건별 정량·정성 분석 | 표본 수와 함께 슬라이스를 검토한다. 사례별 판정과 사람의 해석을 구분한다 |
| 6 | 보고와 후속 설계 | 한계와 미확인 사항을 남긴다. API는 설계까지만 다룬다 |

> [!note] 갱신됨 (2026-12-24)
> 두 검증셋에서 평가 32건과 비교 22건을 마쳤다.
> [지표 합계 대조](../../../records/experiments/detection-v2-results.md#실행별-합계-재확인)와 조건별 정량 분석을 마쳤다.
> [전환 회귀 시험](../../../records/datasets/dataset-migration-results.md#4-실행-기록과-복원-검증)에서는 YOLOX-S 한 건을 재현했다.
> 사례별 원인 검수와 다음 실험 선정은 진행할 일이다.

평가를 반복할 때는 2단계부터 입력과 지표를 확인한다.
2단계에서 합계가 다르면 [예측 재사용 조건](../../../specs/evaluation/eval-inference-architecture.md#기존-예측-재사용)을 대조한다.
같은 가중치와 라벨, 같은 신뢰도·IoU 기준을 썼는지 확인한다.
원인을 확인할 때까지 모델 간 차이로 해석하지 않는다.
[평가 완료 조건](../evaluation/evaluation-spec.md#4-완료-조건)을 확인한 뒤 후보를 논의한다.

## 4. 작업 분해와 완료 조건

| TASK | 하는 일 | 완료 조건 | 입력 | 출력 |
|---|---|---|---|---|
| TASK-01 품질 검증 | 매핑, 상자 범위, class, 손상 파일, 분포, 중복·분할 간 누출을 검사한다 | 수치와 이미지로 데이터가 목적에 맞는지 확인한다 | `data/processed/full/<데이터셋>/` | `outputs/data/val/<데이터셋>/` |
| TASK-02 기준 관리 | 모델 레지스트리를 만든다. 가중치 9개를 평가한다 | 파인튜닝 전후 4쌍과 YOLO9-S 대비 P2를 비교한다 | `weights/`, `outputs/runs/detect/` | `configs/eval/models.yaml`, 평가 실행 |
| TASK-03 추론 | 모델 로딩, 배치 추론, 좌표 변환, 직렬화, 지연 측정 | 모델·checkpoint만 바꿔 여러 이미지를 추론하고 저장한다 | 레지스트리, 이미지 | `predictions.json` |
| TASK-04 정량 평가 | COCO AP, 고정 기준값 P/R/F1/TP/FP/FN, 곡선, 이미지별 결과, 배경 이미지 오검출 | 같은 조건에서 개선·저하를 판단한다 | `predictions.json`, COCO JSON | `metrics.json` 외 |
| TASK-05 메타데이터 | 이미지·객체 메타데이터 표를 만든다. 출처와 누락을 구분한다 | 모델과 무관하게 같은 표로 평가셋을 나눈다 | `manifest.csv`, COCO JSON, 101 원본 `meta` | `data/processed/full/metadata/<데이터셋>/` |
| TASK-06 슬라이스 평가 | 메타데이터 값마다 지표를 계산한다. 표본 부족을 표시한다 | 강한 환경과 약한 환경을 찾는다 | 평가 결과, 메타데이터 | `slices.csv` |
| TASK-07 정성 평가 | TP·FP·FN·낮은 IoU·낮은 신뢰도 사례를 골라 같은 이미지에서 두 모델의 판정을 검토한다 | 실패 상황을 이미지와 수치로 함께 본다 | 평가 결과, 메타데이터 | `qualitative/cases.csv`, `comparison.csv`, FiftyOne 뷰 |
| TASK-08 MLflow | 평가 Run 기록, 확장 tag, Description, 학습 Run 연결, 실패 Run 표시 | 목적·설정·결과를 찾고 재현한다 | 평가 결과 | MLflow Run |
| TASK-09 API | 요청·응답, 모델 선택, 검증, 오류, 수명, 컨테이너 연동을 설계한다 | 외부 호출 인터페이스가 정의된다 | 추론 엔진 | [inference-api-spec](../inference/inference-api-spec.md) |
| TASK-10 개선 전략 | 관찰 → 문제 → 원인 가설 → 전략 → 실험 설계 → 평가 기준 | 다음 실험의 가설과 검증 방법이 있다 | 평가·슬라이스·정성 결과 | 보고서 |

### 평가 결과와 후속 실험

- [기준선 평가 보고서](../../../records/experiments/baseline-evaluation-report.md)에서 최초 평가와 P2 보완 평가를 구분한다.
- [오류 분석과 개선 전략](../evaluation/error-analysis-strategy.md)에서 실패 사례와 후속 실험을 확인한다.

## 5. 문서 목록

| 문서 | 확인할 내용 |
|---|---|
| [데이터셋 전환](../data/dataset-migration-plan.md) | 입력 연결, 폴더 이동과 보류 조건 |
| [평가 요구사항](../evaluation/evaluation-spec.md) | 기능·비기능 요구사항과 납품 기준 제안 |
| [추론·평가 구조](../../../specs/evaluation/eval-inference-architecture.md) | 모듈, 데이터 흐름과 파일 형식 |
| [메타데이터](../../../specs/data/metadata-schema.md) | 조건별 평가에 쓰는 표와 생성 기록 |
| [평가 프로토콜](../../../specs/evaluation/evaluation-protocol.md) | 비교 조건, 지표와 모델 역할 |
| [추론 API](../inference/inference-api-spec.md) | 구현 전 설계와 열린 조건 |
| [MLflow](../../../specs/tracking/mlflow-tracking-spec.md) | 실행별 입력과 지표 조회 |
| [기준선](../../phase_1/baseline/baseline-spec.md) | 기준 모델 후보와 기기 측정 조건 |
| [v2 결과](../../../records/experiments/detection-v2-results.md) | 실제 가중치별 결과와 오류 분포 |

## 6. 위험과 가정

| 항목 | 내용 | 대응 |
|---|---|---|
| 공유 작업 폴더 | 여러 에이전트가 같은 폴더와 git stage를 쓴다 | 자기 파일만 이름으로 stage한다. 테스트 결과에 섞인 변경이 있는지 적는다 |
| GPU 공유 | 평가 추론은 GPU를 쓴다. 다른 작업과 겹치면 지연 측정이 흔들린다 | 지연 측정 전에 GPU 사용 상태를 기록한다 |
| LibreYOLO 동작 | 2026-12-11에 `lab`에서 확인했다. 버전이 바뀌면 다시 확인한다 | [eval-inference-architecture 6절](../../../specs/evaluation/eval-inference-architecture.md#6-libreyolo-연동-지점) |
| `data/raw` 접근 | 101 원본 `meta` 보강은 원본 링크가 있어야 한다 | 없으면 보강 필드를 `unknown`으로 둔다 |
| 선정 편향 | v2 val에는 과거 모델 선택에 쓴 이미지가 들어 있다 | 결과를 검증 성능으로 명시한다. 독립 시험 성능으로 해석하지 않는다 |
