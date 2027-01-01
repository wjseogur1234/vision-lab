---
type: overview
version: "0.21.0"
tags: [wiki, index]
sources: ["wiki/records/datasets/validation-overview.md", "wiki/specs/evaluation/qualitative-evaluation.md", "wiki/specs/adr/adr-0015-fiftyone-saved-views.md", "wiki/specs/adr/adr-0014-task-first-experiments.md", "wiki/specs/tracking/experiment-classification-log-design.md", "../README.md", "wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/specs/tracking/ssot-spec.md", "wiki/specs/adr/adr-0012-experiment-and-run-identity.md", "wiki/AGENTS.md", "wiki/GLOSSARY.md", "wiki/records/datasets/dataset-migration-results.md", "wiki/specs/data/dataset-identity.md"]
created: 2026-11-16
updated: 2027-01-01
---

# Index

vision-lab은 CCTV 영상에서 보행자를 검출한다.
처음 참여한다면 [프로젝트 개요](overview.md)와 [환경 구성](../../README.md#환경-구성)부터 확인한다.

| 할 일 | 시작할 곳 | 결과 확인 |
|---|---|---|
| 학습한 모델을 다시 평가한다 | [검증셋 준비](plans/phase_0/data/dataset-split-plan.md#현재-검증셋을-준비하는-방법) → [기존 가중치 평가](../../README.md#기존-가중치-평가) | [평가 지표](GLOSSARY.md#평가-지표) |
| 검증본과 연결된 모델을 찾는다 | [데이터셋에서 검수 화면까지](overview.md#데이터셋에서-검수-화면까지) → [검증본 이름](specs/data/dataset-identity.md#64-실행-인덱스와-검수-등록) | [연결 상태와 조치](specs/tracking/mlflow-tracking-spec.md#fiftyone-연결-상태) |
| 오류 사례를 검토하고 원인을 적는다 | [모델별 필터](specs/evaluation/qualitative-evaluation.md#모델별-라벨과-오류-필터) → [검토용 표 만들기](specs/evaluation/qualitative-evaluation.md#검토용-표-만들기) | [원인과 관찰 기록하기](specs/evaluation/qualitative-evaluation.md#원인과-관찰-기록하기) |
| 검수 환경을 복구한다 | [모드별 볼륨](../../README.md#fiftyone에서-가공-데이터셋-살펴보기) → [val 검수 복구 순서](specs/tracking/ssot-spec.md#val-검수-복구-순서) | [별도 보존 자료](specs/tracking/ssot-spec.md#5-별도-보존이-필요한-기록) |
| 같은 실행의 지표와 이미지 판정을 찾는다 | [실험 디렉토리 트리와 MLflow·FiftyOne 흐름도](specs/tracking/experiment-classification-log-design.md#7-outputs와-mlflow-fiftyone에서-실행-찾기) | [실행별 위치](../../outputs/reports/index.md#실행별-위치) · [색인 열의 기준](specs/tracking/ssot-spec.md#1-같은-실행인지-확인한다) |
| RF-DETR-S의 50·100에폭 결과를 대조한다 | [학습·평가·비교 Run 열기](specs/tracking/experiment-classification-log-design.md#rf-detr-s-50에폭과-100에폭-비교) | [전체 가중치별 결과](records/experiments/detection-v2-results.md#6-전체-가중치별-정량-평가) |
| 데이터셋 이름과 이전 경로를 찾는다 | [표준 이름 읽기](GLOSSARY.md#표준-이름-읽기) → [이전 이름 대응표](records/datasets/dataset-migration-results.md#1-이전-이름과-현재-폴더) | [실행별 입력](../../README.md#데이터셋과-과거-실행-찾기) |
| 전체 데이터를 복구하거나 표본을 만든다 | [가공 데이터 경로](../../README.md#가공-데이터-경로) | [DVC 복구](specs/data/dvc-tracking.md#복구-순서) · [표본 생성](../../README.md#원본에서-새로-만들기) |
| 새 모델을 학습한다 | [데이터 준비](overview.md#원자료에서-학습할-때) → [학습 명령](../../README.md#학습) | [실행 기록 조회](plans/phase_1/tracking/training-naming-plan.md#실제-실행-기록-확인) |
| 두 모델의 차이를 분석한다 | [비교 조건](specs/evaluation/evaluation-protocol.md#10-비교-규칙) → [비교 명령](../../README.md#두-평가-실행-비교) | [수치 비교](specs/evaluation/quantitative-evaluation.md) · [이미지 검토](specs/evaluation/qualitative-evaluation.md) |

계획은 앞으로 할 일과 완료 조건을 다룬다.
스펙은 현재 구현을, 기록은 조사 시점의 결과를 설명한다.
변경 이력은 [작업 기록](log.md)에서 찾는다.

> [!note] 로컬 자료를 여는 방법
> `outputs/`와 가공 데이터 링크는 해당 파일이 있는 환경에서 연다.
> `127.0.0.1` 링크는 해당 서비스를 시작한 뒤 연다.

## 공통 — 개요, 용어
- [overview](overview.md) — 프로젝트 목표와 진행 단계, 데이터 흐름, 실행 방법
- [GLOSSARY](GLOSSARY.md) — 보행자 검출, 데이터와 모델 비교, FPPI·LAMR과 알람 특이도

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
- **진행** [phase2-plan](plans/phase_2/roadmap/phase2-plan.md) — v2 정량 평가 결과, 오류 사례 검수와 후속 분석 순서

#### 데이터 (`data`)
- **진행** [dataset-migration-plan](plans/phase_2/data/dataset-migration-plan.md) — 0~7단계의 식별·복원·물리 이동과 보류 기준
- **진행** [codex-dataset-migration](plans/phase_2/data/codex-dataset-migration.md) — 기존 기록 보호, 중단 조건과 작업 재개 순서

#### 평가와 오류 분석 (`evaluation`)
- **진행** [evaluation-spec](plans/phase_2/evaluation/evaluation-spec.md) — 추론·평가 요구사항, KISA 시험 방식과 모델·솔루션 성능 목표, 특이도 시험 설계
- **대기** [error-analysis-strategy](plans/phase_2/evaluation/error-analysis-strategy.md) — 기존 3분할 오류 사례, v2 재확인 항목과 후속 실험 8건

#### 추론과 API (`inference`)
- **진행** [inference-api-spec](plans/phase_2/inference/inference-api-spec.md) — 단일 이미지 검출 요청과 응답, 오류, 모델 수명 (설계 단계)

## 스펙 — 현재 구조, 코드, 규격, 결정
주제별 규격은 [코드와 설정](specs/AGENTS.md#코드와-문서)을 따른다. 설계 이유는 결정 기록에서 찾는다.

### 데이터
- [dataset-identity](specs/data/dataset-identity.md) — 가공본별 샘플 식별, 프레임 참조, 이미지 공유와 계보, MLflow 실험과 검수본 대응표
- [raw-manifest](specs/data/raw-manifest.md) — 원본 대응표의 열과 이미지·영상·라벨 누락 검사
- [dvc-tracking](specs/data/dvc-tracking.md) — 등록본 13개와 학습 설정 복구, 현행 보조 자료, 2분할 v2와 [110 보정 v3](specs/data/dvc-tracking.md#110-학습-라벨-보정-v3), 공유 이미지 복원, 외부 원본과 첫 50에폭·전체 100에폭 최고점 및 학습 종료본 복원
- [metadata-schema](specs/data/metadata-schema.md) — 이미지·정답 상자별 메타데이터, 비교용 생성 기록과 해시

### 학습
- [training-architecture](specs/training/training-architecture.md) — 전처리와 학습 진입점, Hydra 설정과 LibreYOLO 연동
- [training-logging-design](specs/training/training-logging-design.md) — 학습 실행과 시도, 재개, 로그, 체크포인트와 MLflow 연결

### 추론·평가
- [eval-inference-architecture](specs/evaluation/eval-inference-architecture.md) — 추론·평가 실행, 독립 비교, 추론용 모델 내보내기와 검증
- [evaluation-protocol](specs/evaluation/evaluation-protocol.md) — 가중치 9개, v2 검증과 이전 test, 자동 검사와 수동 확인, 지표 계산
- [quantitative-evaluation](specs/evaluation/quantitative-evaluation.md) — 정량 평가 방법. 전체·환경별 성능 비교와 검토 대상 선정
- [qualitative-evaluation](specs/evaluation/qualitative-evaluation.md) — val 자동 검수와 과거 실행 선택, 모델별 라벨과 이미지·객체 오류 필터

### 실험 기록
- [ssot-spec](specs/tracking/ssot-spec.md) — MLflow 원본과 작업 링크, 실행·입력 상태 판독, 검수 백업과 복구
- [mlflow-tracking-spec](specs/tracking/mlflow-tracking-spec.md) — 작업·데이터셋별 실험명, Run 기록과 기존 실험 이관
- [experiment-classification-log-design](specs/tracking/experiment-classification-log-design.md) — outputs·MLflow·FiftyOne 조회, 실험 분류와 설정 차이

### 결정

ADR은 결정 당시의 근거를 보존한다.
실험과 실행의 식별 기준은 ADR-0014에 기록했다.
현재 실행명과 실험 그룹은 [MLflow 기록 규격](specs/tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)을 따른다.

- [adr-0001-coco-json-labels](specs/adr/adr-0001-coco-json-labels.md) — 라벨 형식 COCO JSON, 이미지 복사 없음 (승인)
- [adr-0002-scripts-by-output-stage](specs/adr/adr-0002-scripts-by-output-stage.md) — 실행 스크립트 산출물 단계 분리, Hydra는 scripts만 (승인)
- [adr-0007-video-frames-image-root](specs/adr/adr-0007-video-frames-image-root.md) — 110 MP4 프레임 추출, 합친 데이터셋의 이미지 루트 링크 (제안)
- [adr-0008-resized-ssd-training-copy](specs/adr/adr-0008-resized-ssd-training-copy.md) — 640×360 해상도 축소본과 SSD 저장 방식 (승인)
- [adr-0013-dataset-release-identity](specs/adr/adr-0013-dataset-release-identity.md) — 데이터셋 릴리스와 실행별 입력 분리 (승인)
- [adr-0014-task-first-experiments](specs/adr/adr-0014-task-first-experiments.md) — 작업과 데이터셋 약칭으로 실험 묶기 (승인)
- [adr-0015-fiftyone-saved-views](specs/adr/adr-0015-fiftyone-saved-views.md) — 모델·체크포인트별 저장 뷰와 MLflow 링크 (승인)

### 이전 결정
- [adr-0003-training-run-naming](specs/adr/adr-0003-training-run-naming.md) — 최초 학습 실행 폴더 이름. ADR-0004가 대체
- [adr-0004-short-run-dataset-names](specs/adr/adr-0004-short-run-dataset-names.md) — 실행명, MLflow experiment, 출처 태그. ADR-0005가 승계
- [adr-0005-processed-dataset-names](specs/adr/adr-0005-processed-dataset-names.md) — 가공 데이터셋 이름과 버전. ADR-0006이 승계
- [adr-0006-mlflow-experiment-names](specs/adr/adr-0006-mlflow-experiment-names.md) — 보행자 검출 실험 이름과 이전 실행 조회. ADR-0009가 대체
- [adr-0009-experiment-classification-and-log-separation](specs/adr/adr-0009-experiment-classification-and-log-separation.md) — 학습·평가 실험 분리와 로그 분류. ADR-0012가 대체
- [adr-0010-local-folder-matches-mlflow-run-name](specs/adr/adr-0010-local-folder-matches-mlflow-run-name.md) — 로컬 실행 폴더명과 MLflow Run Name 1:1 일치. ADR-0011이 대체
- [adr-0011-detect-output-hierarchy-and-run-naming](specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md) — 실행 유형별 폴더와 번호 규칙. ADR-0012가 대체
- [adr-0012-experiment-and-run-identity](specs/adr/adr-0012-experiment-and-run-identity.md) — 데이터셋·연구 목적별 그룹. ADR-0014가 대체

## 기록 — 실험 결과, 데이터셋·라이브러리 조사
실험 결과를 인용할 때는 데이터 분할과 측정일을 함께 확인한다. 라이브러리 조사에는 확인 당시의 버전이 적혀 있다.

### 실험 결과
- [detection-v2-results](records/experiments/detection-v2-results.md) — v2 정량 평가 32건, 모델별 목표 격차와 메타데이터별 오류 분석
- [baseline-comparison-e50](records/experiments/baseline-comparison-e50.md) — 학습 5건의 첫 50에폭과 전체 100에폭 비교, 에폭별 mAP와 실행 ID
- [baseline-evaluation-report](records/experiments/baseline-evaluation-report.md) — 재평가 전 저장 현황, 모델 ID, v2 공통 표본과 과거 3분할 결과
- [evaluation-code-review](records/experiments/evaluation-code-review.md) — 추론·평가 코드의 임계값·지연 측정 수정 결과와 미검증 항목

### 데이터셋
- [dataset-migration-results](records/datasets/dataset-migration-results.md) — 이전 이름 대응표, 표준본 13개와 보류 4개, 실행·검수 기록 대조
- [validation-overview](records/datasets/validation-overview.md) — 학습 이미지 제외와 원본·640 검증 쌍의 날씨·시간대·보행자 수 교차 분포
- [aihub-101-cctv](records/datasets/aihub-101-cctv.md) — AI Hub 101 CCTV 이미지와 COCO 라벨, 보행자 범주 ID 7
- [aihub-095-accident](records/datasets/aihub-095-accident.md) — AI Hub 095 사고 영상과 영상 단위 라벨, 상자 라벨 없음
- [aihub-110-child-zone](records/datasets/aihub-110-child-zone.md) — AI Hub 110 어린이 보호구역 영상과 VOC XML, 프레임 대응

### LibreYOLO
- [libreyolo-models](records/libreyolo/libreyolo-models.md) — 학습 설정 모델 7개와 P2 초기 가중치 준비 방법
- [libreyolo-dataset-formats](records/libreyolo/libreyolo-dataset-formats.md) — LibreYOLO 작업별 라벨 형식, 데이터셋 YAML과 폴더 구조
- [libreyolo-metrics](records/libreyolo/libreyolo-metrics.md) — 학습 기록 위치, 손실, COCO 지표, 신뢰도 기준값과 별칭
- [libreyolo-mlflow](records/libreyolo/libreyolo-mlflow.md) — LibreYOLO의 MLflow 지원 범위와 도입 당시 검토 기록
- [libreyolo-model-reference](records/libreyolo/libreyolo-model-reference.md) — LibreYOLO 모델 목록과 PyPI 배포 정보 (원자료)
