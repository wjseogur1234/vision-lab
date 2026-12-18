---
type: plan
version: "0.0.0-draft.13"
status: 진행
tags: [plan, evaluation, inference, roadmap]
phase: [2]
sources: ["wiki/plans/phase_1/baseline/baseline-spec.md", "wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/records/experiments/baseline-comparison-e50.md", "wiki/specs/training/training-architecture.md", "wiki/specs/adr/adr-0002-scripts-by-output-stage.md", "wiki/specs/adr/adr-0004-short-run-dataset-names.md", "wiki/specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md", "wiki/specs/adr/adr-0009-experiment-classification-and-log-separation.md", "wiki/records/experiments/baseline-evaluation-report.md", "wiki/plans/phase_2/evaluation/error-analysis-strategy.md", "wiki/GLOSSARY.md"]
created: 2026-12-11
updated: 2026-12-18
---

# Phase 2 통합 개발 계획

Phase 2는 추론, 평가, API 설계를 다룬다.
옛 Phase 2(추론, API)와 옛 Phase 3(테스트, 평가)를 2026-12-11에 합쳤다.
이 페이지는 작업 순서, 작업 분해, 완료 조건을 적는다.

- 요구사항: [evaluation-spec](../evaluation/evaluation-spec.md)
- 구조: [eval-inference-architecture](../../../specs/evaluation/eval-inference-architecture.md)
- 평가 기준: [evaluation-protocol](../../../specs/evaluation/evaluation-protocol.md)
- 메타데이터: [metadata-schema](../../../specs/data/metadata-schema.md)
- API: [inference-api-spec](../inference/inference-api-spec.md)

## 1. 목적과 범위

- 기존 모델을 같은 조건으로 평가한다.
- 성능 개선 실험의 근거와 도구를 만든다.
- Phase 1의 50에폭 학습 가중치와 [기준 가중치](../../../GLOSSARY.md#모델-비교)를 비교한다.
- P2 기준 가중치는 0에폭에서 별도로 만들었다. 새 파인튜닝은 범위 밖이다.

| 범위 안 | 범위 밖 |
|---|---|
| 데이터 품질 검증, 메타데이터, 추론, 정량·슬라이스·정성 평가 | 새 학습, 재라벨링 |
| 평가 Run의 MLflow 기록, 학습 Run 연결 | 기존 MLflow Run 수정·삭제 |
| 추론 API 설계 | API 배포, Orin Nano 최적화(TensorRT 등) |
| 오류 분석, 개선 실험 설계 | 개선 실험 실행 |

## 2. 확정한 결정 (2026-12-11 사용자 승인)

> [!note] 갱신됨 (2026-12-12)
> 아래 표는 2026-12-11 승인 당시의 기록이다.
> 1A·2A의 현행 규칙은 [ADR-0009](../../../specs/adr/adr-0009-experiment-classification-and-log-separation.md)와 [ADR-0011](../../../specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md)을 따른다.
> 새 평가의 기본 결과 경로는 `outputs/runs/detect/eval/`이다.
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

원문 지침의 순서를 따른다. 1건을 조정했다.

| 순서 | 작업 | 담당 | 산출물 |
|---|---|---|---|
| 00 | 기존 프로젝트 분석 | w8:pE | 분석 보고(완료) |
| 01 | 계획·설계 문서 | w8:pB | 이 페이지와 설계 문서 6건, 기존 문서 갱신 |
| 02 | 데이터 품질 검증 (TASK-01) | w8:pE | `data.validate`, `scripts/data/validate_dataset.py` |
| 03 | 추론 파이프라인 (TASK-03) | w8:pE | `infer` 패키지, `scripts/infer/run_inference.py` |
| 04 | 정량 평가 (TASK-04) | w8:pE | `eval.metrics`, `scripts/eval/evaluate.py` |
| 09a | 평가 Run의 MLflow 기록 (TASK-08 일부) | w8:pE | `tracking.eval` |
| 05 | 파인튜닝 전후 평가 (TASK-02) | w8:pE | 가중치 9개의 검증 결과와 모델 레지스트리 |
| 06 | 메타데이터 (TASK-05) | w8:pE | `data.metadata`, `scripts/data/build_metadata.py` |
| 07 | 슬라이스 평가 (TASK-06) | w8:pE | `eval.slices` |
| 08 | 정성 평가 (TASK-07) | w8:pE | `eval.qualitative`, `scripts/eval/compare_models.py` |
| 09b | 학습 Run 확장 tag, 실패 Run 규격 (TASK-08 나머지) | w8:pE | `tracking.train` 갱신 |
| 10 | API 설계 반영 확인 (TASK-09) | w8:pE | 추론 엔진이 API 설계와 맞는지 확인 |
| 11 | 오류 분석·개선 전략 (TASK-10) | w8:pE | 보고서 2건(4절) |
| 12 | 통합 테스트, 문서 마감 | w8:pE | 테스트, 문서와 코드 대조 |

> [!note] 조정: 09a를 04 바로 뒤로 옮겼다
> 05에서 기준 가중치와 학습 가중치를 평가한다.
> 그 첫 실행부터 표준 tag와 학습 Run 연결을 MLflow에 남기려고 09a를 먼저 한다.
> 09b(학습 Run 쪽 변경)는 평가와 관계가 없어서 원래 자리에 둔다.

## 4. 작업 분해와 완료 조건

| TASK | 하는 일 | 완료 조건 | 입력 | 출력 |
|---|---|---|---|---|
| TASK-01 품질 검증 | 매핑, 상자 범위, class, 손상 파일, 분포, 중복·분할 간 누출을 검사한다. GT 상자를 그린다 | 수치와 이미지로 데이터가 목적에 맞는지 확인한다 | `data/processed/<데이터셋>/` | `outputs/runs/detect/eval/data/<데이터셋>/` |
| TASK-02 기준 관리 | 모델 레지스트리를 만든다. 가중치 9개를 평가한다 | 파인튜닝 전후 4쌍과 YOLO9-S 대비 P2를 비교한다 | `weights/`, `outputs/runs/detect/train/` | `configs/eval/models.yaml`, 평가 실행 |
| TASK-03 추론 | 모델 로딩, 배치 추론, 좌표 변환, 직렬화, 지연 측정, 시각화 | 모델·checkpoint만 바꿔 여러 이미지를 추론하고 저장한다 | 레지스트리, 이미지 | `predictions.jsonl` |
| TASK-04 정량 평가 | COCO AP, 고정 기준값 P/R/F1/TP/FP/FN, 곡선, 이미지별 결과, 배경 이미지 오검출 | 같은 조건에서 개선·저하를 판단한다 | `predictions.jsonl`, COCO JSON | `metrics.json` 외 |
| TASK-05 메타데이터 | 이미지·객체 메타데이터 표를 만든다. 출처와 누락을 구분한다 | 모델과 무관하게 같은 표로 평가셋을 나눈다 | `manifest.csv`, COCO JSON, 101 원본 `meta` | `data/processed/metadata/<데이터셋>/` |
| TASK-06 슬라이스 평가 | 메타데이터 값마다 지표를 계산한다. 표본 부족을 표시한다 | 강한 환경과 약한 환경을 찾는다 | 평가 결과, 메타데이터 | `slices.csv` |
| TASK-07 정성 평가 | TP·FP·FN·낮은 IoU·낮은 신뢰도 사례를 골라 그린다. 두 모델을 나란히 그린다 | 실패 상황을 이미지와 수치로 함께 본다 | 평가 결과, 메타데이터 | `qualitative/`, 비교 폴더 |
| TASK-08 MLflow | 평가 Run 기록, 확장 tag, Description, 학습 Run 연결, 실패 Run 표시 | 목적·설정·결과를 찾고 재현한다 | 평가 결과 | MLflow Run |
| TASK-09 API | 요청·응답, 모델 선택, 검증, 오류, 수명, 컨테이너 연동을 설계한다 | 외부 호출 인터페이스가 정의된다 | 추론 엔진 | [inference-api-spec](../inference/inference-api-spec.md) |
| TASK-10 개선 전략 | 관찰 → 문제 → 원인 가설 → 전략 → 실험 설계 → 평가 기준 | 다음 실험의 가설과 검증 방법이 있다 | 평가·슬라이스·정성 결과 | 보고서 |

### 평가 결과와 후속 실험

- [기준선 평가 보고서](../../../records/experiments/baseline-evaluation-report.md)에서 최초 평가와 P2 보완 평가를 구분한다.
- [오류 분석과 개선 전략](../evaluation/error-analysis-strategy.md)에서 실패 사례와 후속 실험을 확인한다.

## 5. 문서 목록

| 문서 | 내용 | 상태 |
|---|---|---|
| 이 페이지 | 통합 계획, 순서, 완료 조건 | 초안 |
| [evaluation-spec](../evaluation/evaluation-spec.md) | 기능·비기능 요구사항 | 초안 |
| [eval-inference-architecture](../../../specs/evaluation/eval-inference-architecture.md) | 모듈, 의존 관계, 데이터 흐름, 파일 형식 | 초안 |
| [metadata-schema](../../../specs/data/metadata-schema.md) | 메타데이터 표 정의 | 초안 |
| [evaluation-protocol](../../../specs/evaluation/evaluation-protocol.md) | 비교 조건, 지표 정의, 모델 역할 | 초안 |
| [inference-api-spec](../inference/inference-api-spec.md) | 추론 API 설계 | 초안 |
| [mlflow-tracking-spec](../../../specs/tracking/mlflow-tracking-spec.md) | 7절 평가 Run 규칙 추가 | 초안 갱신 |
| [baseline-spec](../../phase_1/baseline/baseline-spec.md) | 기준 모델과 합격 기준. 모델 역할과의 대응 | 초안 |

## 6. 위험과 가정

| 항목 | 내용 | 대응 |
|---|---|---|
| 공유 작업 폴더 | 여러 에이전트가 같은 폴더와 git stage를 쓴다 | 자기 파일만 이름으로 stage한다. 테스트 결과에 섞인 변경이 있는지 적는다 |
| GPU 공유 | 평가 추론은 GPU를 쓴다. 다른 작업과 겹치면 지연 측정이 흔들린다 | 지연 측정 전에 GPU 사용 상태를 기록한다 |
| LibreYOLO 동작 | 2026-12-11에 `lab`에서 확인했다. 버전이 바뀌면 다시 확인한다 | [eval-inference-architecture 6절](../../../specs/evaluation/eval-inference-architecture.md#6-libreyolo-연동-지점) |
| `data/raw` 접근 | 101 원본 `meta` 보강은 원본 링크가 있어야 한다 | 없으면 보강 필드를 `unknown`으로 둔다 |
| test 편향 | test를 여러 번 보면 test에 맞춰진다 | test 평가는 1회만 한다. 실행마다 기록을 남긴다 |
