---
type: overview
version: "0.8.0-draft.58"
tags: [wiki, index]
sources: ["wiki/AGENTS.md", "wiki/GLOSSARY.md"]
created: 2026-11-16
updated: 2026-12-20
---

# Index

처음 읽을 때는 [개요](overview.md)와 [용어집](GLOSSARY.md)을 본다.
앞으로 할 일은 계획, 지금 코드가 따르는 구조와 규격은 스펙에서 찾는다.
실험 결과와 조사 내용은 기록에서 찾는다.
`outputs/`와 가공 데이터 링크는 로컬 자료가 필요하다.
`127.0.0.1` 링크는 해당 서비스를 실행한 환경에서 연다.
페이지의 Phase는 frontmatter의 `phase`에 적는다.

## 공통 — 개요, 용어
- [overview](overview.md) — 프로젝트 목표와 진행 단계, 데이터 흐름, 실행 방법
- [GLOSSARY](GLOSSARY.md) — 보행자 검출 용어 70개. 데이터, 실험 기록, 모델 비교, 추론, 정량·정성 평가

## 계획 — 요구사항, 작업 계획, 개선 전략
상태는 `대기`, `진행`, `완료`, `보류`다. [plans 규칙](plans/AGENTS.md#상태)을 따른다.

### Phase 0 — 데이터셋

#### 데이터셋 (`data`)
- **진행** [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md) — 기존 train 유지, 통합 val과 중복 촬영 묶음 제외, 새 배정안 구분

### Phase 1 — 학습, 실험 관리

#### 실행 기록 (`tracking`)
- **완료** [training-logging-plan](plans/phase_1/tracking/training-logging-plan.md) — 학습 실행 기록 1차 구현과 검증 이력
- **완료** [training-naming-plan](plans/phase_1/tracking/training-naming-plan.md) — 타임스탬프와 모델·실행 ID 조회, 이전 번호 체계의 검증 기록

#### 기준 모델 (`baseline`)
- **진행** [baseline-spec](plans/phase_1/baseline/baseline-spec.md) — 첫 50에폭 최고점, v2 검증과 Orin Nano 30 fps 목표

#### 학습 실험 (`experiments`)
- **대기** [aihub-110-comparison](plans/phase_1/experiments/aihub-110-comparison.md) — EXP-00~04의 학습 조건, 혼합·110 전용 v2 검증 구분
- **대기** [aihub-110-only](plans/phase_1/experiments/aihub-110-only.md) — 방법 A, 혼합 train 중 110 단독 학습과 101 대조군
- **대기** [aihub-110-mixed](plans/phase_1/experiments/aihub-110-mixed.md) — 방법 B, 학습 이미지 투입 비율 70대 30 제안
- **대기** [aihub-110-finetuning](plans/phase_1/experiments/aihub-110-finetuning.md) — 방법 C, P2와 D-FINE의 첫 50에폭 최고점에서 110 추가 학습

### Phase 2 — 추론, 평가, API

#### 통합 계획 (`roadmap`)
- **진행** [phase2-plan](plans/phase_2/roadmap/phase2-plan.md) — v2 지표 검증, 가중치 재평가와 후속 분석 순서

#### 평가와 오류 분석 (`evaluation`)
- **진행** [evaluation-spec](plans/phase_2/evaluation/evaluation-spec.md) — 추론과 평가의 기능 요구사항, 검증 방법과 완료 조건
- **대기** [error-analysis-strategy](plans/phase_2/evaluation/error-analysis-strategy.md) — 기존 3분할 오류 사례, v2 재확인 항목과 후속 실험 8건

#### 추론과 API (`inference`)
- **진행** [inference-api-spec](plans/phase_2/inference/inference-api-spec.md) — 단일 이미지 검출 요청과 응답, 오류, 모델 수명 (설계 단계)

## 스펙 — 현재 구조, 코드, 규격, 결정
중분류는 `specs/`의 주제 폴더와 같다: 데이터 `data/`, 학습 `training/`, 추론·평가 `evaluation/`, 실험 기록 `tracking/`, 결정 `adr/`. [specs 규칙](specs/AGENTS.md#주제-폴더)을 따른다.

### 데이터
- [raw-manifest](specs/data/raw-manifest.md) — 원본 대응표의 열과 이미지·영상·라벨 누락 검사
- [dvc-tracking](specs/data/dvc-tracking.md) — 2분할 v2와 공유 이미지 복원, 외부 원본·평가용 최고점·학습 종료본의 DVC 추적
- [metadata-schema](specs/data/metadata-schema.md) — 이미지·정답 상자별 메타데이터, 비교용 생성 기록과 해시

### 학습
- [training-architecture](specs/training/training-architecture.md) — 전처리와 학습 진입점, Hydra 설정과 LibreYOLO 연동
- [training-logging-design](specs/training/training-logging-design.md) — 학습 실행과 시도, 재개, 로그, 체크포인트와 MLflow 연결

### 추론·평가
- [eval-inference-architecture](specs/evaluation/eval-inference-architecture.md) — 추론·평가 실행, 독립 비교, 추론용 모델 내보내기와 검증
- [evaluation-protocol](specs/evaluation/evaluation-protocol.md) — 가중치 9개, v2 검증과 이전 test, 자동 검사와 수동 확인, 지표 계산
- [quantitative-evaluation](specs/evaluation/quantitative-evaluation.md) — 정량 평가 방법. 전체·환경별 성능 비교와 검토 대상 선정
- [qualitative-evaluation](specs/evaluation/qualitative-evaluation.md) — FiftyOne 타임스탬프 뷰, 사례 선별, 상자 대조와 실패 원인 검증

### 실험 기록
- [mlflow-tracking-spec](specs/tracking/mlflow-tracking-spec.md) — 실험 그룹과 실행명, 이관한 학습 5건과 신규 기록의 차이
- [experiment-classification-log-design](specs/tracking/experiment-classification-log-design.md) — 실험 분류, 로컬 기록과 MLflow 연결, 설정 차이와 실행 이력

### 결정

ADR은 결정 당시의 근거를 보존한다.
[ADR-0009·0011과 현재 구현의 차이](specs/tracking/experiment-classification-log-design.md#31-experiment-생성분리-기준)를 확인한다.
현재 실행명과 실험 그룹은 [MLflow 기록 규격](specs/tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)을 따른다.

- [adr-0001-coco-json-labels](specs/adr/adr-0001-coco-json-labels.md) — 라벨 형식 COCO JSON, 이미지 복사 없음 (승인)
- [adr-0002-scripts-by-output-stage](specs/adr/adr-0002-scripts-by-output-stage.md) — 실행 스크립트 산출물 단계 분리, Hydra는 scripts만 (승인)
- [adr-0007-video-frames-image-root](specs/adr/adr-0007-video-frames-image-root.md) — 110 MP4 프레임 추출, 합친 데이터셋의 이미지 루트 링크 (제안)
- [adr-0008-resized-ssd-training-copy](specs/adr/adr-0008-resized-ssd-training-copy.md) — 640×360 해상도 축소본과 SSD 저장 방식 (승인)
- [adr-0009-experiment-classification-and-log-separation](specs/adr/adr-0009-experiment-classification-and-log-separation.md) — 도입 당시 학습·평가 실험 분리와 스모크 로컬 기록 (승인)
- [adr-0011-detect-output-hierarchy-and-run-naming](specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md) — 타임스탬프 전환 전 검출 실행 폴더와 모델 식별자 순서 (승인)

### 이전 결정
- [adr-0003-training-run-naming](specs/adr/adr-0003-training-run-naming.md) — 최초 학습 실행 폴더 이름. ADR-0004가 대체
- [adr-0004-short-run-dataset-names](specs/adr/adr-0004-short-run-dataset-names.md) — 실행명, MLflow experiment, 출처 태그. ADR-0005가 승계
- [adr-0005-processed-dataset-names](specs/adr/adr-0005-processed-dataset-names.md) — 가공 데이터셋 이름과 버전. ADR-0006이 승계
- [adr-0006-mlflow-experiment-names](specs/adr/adr-0006-mlflow-experiment-names.md) — 보행자 검출 실험 이름과 이전 실행 조회. ADR-0009가 대체
- [adr-0010-local-folder-matches-mlflow-run-name](specs/adr/adr-0010-local-folder-matches-mlflow-run-name.md) — 로컬 실행 폴더명과 MLflow Run Name 1:1 일치. ADR-0011이 대체

## 기록 — 실험 결과, 데이터셋·라이브러리 조사
중분류는 `records/`의 주제 폴더와 같다: 실험 결과 `experiments/`, 원본 데이터셋 `datasets/`, LibreYOLO `libreyolo/`. [records 규칙](records/AGENTS.md#주제-폴더)을 따른다.

### 실험 결과
- [baseline-comparison-e50](records/experiments/baseline-comparison-e50.md) — 학습 5건의 첫 50에폭과 전체 100에폭 비교, 에폭별 mAP와 실행 ID
- [baseline-evaluation-report](records/experiments/baseline-evaluation-report.md) — 평가용 모델 ID, 혼합·110 전용 v2 공통 표본과 메타데이터, 과거 3분할 결과
- [evaluation-code-review](records/experiments/evaluation-code-review.md) — 추론·평가 코드의 임계값·지연 측정 수정 결과와 미검증 항목

### 원본 데이터셋
- [aihub-101-cctv](records/datasets/aihub-101-cctv.md) — AI Hub 101 CCTV 이미지와 COCO 라벨, 보행자 범주 ID 7
- [aihub-095-accident](records/datasets/aihub-095-accident.md) — AI Hub 095 사고 영상과 영상 단위 라벨, 상자 라벨 없음
- [aihub-110-child-zone](records/datasets/aihub-110-child-zone.md) — AI Hub 110 어린이 보호구역 영상과 VOC XML, 프레임 대응

### LibreYOLO
- [libreyolo-models](records/libreyolo/libreyolo-models.md) — 학습 설정 모델 7개와 P2 초기 가중치 준비 방법
- [libreyolo-dataset-formats](records/libreyolo/libreyolo-dataset-formats.md) — LibreYOLO 작업별 라벨 형식, 데이터셋 YAML과 폴더 구조
- [libreyolo-metrics](records/libreyolo/libreyolo-metrics.md) — 학습 손실, COCO 지표, 신뢰도 기준값과 지표 별칭
- [libreyolo-mlflow](records/libreyolo/libreyolo-mlflow.md) — LibreYOLO의 MLflow 지원 범위와 도입 당시 검토 기록
- [libreyolo-model-reference](records/libreyolo/libreyolo-model-reference.md) — LibreYOLO 모델 목록과 PyPI 배포 정보 (원자료)
