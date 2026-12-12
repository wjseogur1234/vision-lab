---
type: overview
version: "0.7.0-draft.32"
tags: [wiki, index]
sources: ["AGENTS.md", "GLOSSARY.md"]
created: 2026-11-16
updated: 2026-12-12
---

# Index

처음 읽을 때는 [개요](overview.md)와 [용어집](../GLOSSARY.md)을 본다.
데이터는 Phase 0, 학습은 Phase 1, 추론과 평가는 Phase 2에서 찾는다.

## 공통 — 목표, 진행 단계, 요구사항
### 종합
- [overview](overview.md) — 프로젝트 목표와 진행 단계, 데이터 흐름, 실행 방법
- [GLOSSARY](../GLOSSARY.md) — 보행자 검출 용어 67개. 데이터, 실험 기록, 모델 비교, 추론, 정량·정성 평가

### 요구사항
- [mlflow-tracking-spec](requirements/mlflow-tracking-spec.md) — 학습·평가 실험, 실행명, 필수 태그와 저장 파일
- [baseline-spec](requirements/baseline-spec.md) — 기준 모델 후보와 합격 기준 초안, Orin Nano 30 fps 목표
- [evaluation-spec](requirements/evaluation-spec.md) — 추론과 평가의 기능 요구사항, 검증 방법과 완료 조건

## Phase 0 — 데이터셋 구조, 전처리, 불러오기
### 원본 데이터셋
- [aihub-101-cctv](phase_0/entities/aihub-101-cctv.md) — AI Hub 101 CCTV 이미지와 COCO 라벨, 보행자 범주 ID 7
- [aihub-095-accident](phase_0/entities/aihub-095-accident.md) — AI Hub 095 사고 영상과 영상 단위 라벨, 상자 라벨 없음
- [aihub-110-child-zone](phase_0/entities/aihub-110-child-zone.md) — AI Hub 110 어린이 보호구역 영상과 VOC XML, 프레임 대응

### 전처리
- [raw-manifest](phase_0/analyses/raw-manifest.md) — 원본 대응표의 열과 이미지·영상·라벨 누락 검사
- [dataset-split-plan](phase_0/analyses/dataset-split-plan.md) — 101 장소 단위 분할, 110 촬영 묶음 분할, 혼합 데이터셋 구성
- [libreyolo-dataset-formats](phase_0/concepts/libreyolo-dataset-formats.md) — LibreYOLO 작업별 라벨 형식, 데이터셋 YAML과 폴더 구조

### 데이터 관리
- [dvc-tracking](phase_0/entities/dvc-tracking.md) — 가공 데이터셋, 추출 프레임, YAML과 가중치의 DVC 추적 범위

### 결정
- [adr-0001-coco-json-labels](../adr/adr-0001-coco-json-labels.md) — 라벨 형식 COCO JSON, 이미지 복사 없음 (승인)
- [adr-0002-scripts-by-output-stage](../adr/adr-0002-scripts-by-output-stage.md) — 실행 스크립트 산출물 단계 분리, Hydra는 scripts만 (승인)
- [adr-0007-video-frames-image-root](../adr/adr-0007-video-frames-image-root.md) — 110 MP4 프레임 추출, 합친 데이터셋의 이미지 루트 링크 (제안)
- [adr-0008-resized-ssd-training-copy](../adr/adr-0008-resized-ssd-training-copy.md) — 640×360 해상도 축소본과 SSD 저장 방식 (승인)

### 이전 결정
- [adr-0005-processed-dataset-names](../adr/adr-0005-processed-dataset-names.md) — 가공 데이터셋 이름과 버전. ADR-0006이 승계

## Phase 1 — 학습
### 설계
- [training-architecture](phase_1/analyses/training-architecture.md) — 전처리와 학습 진입점, Hydra 설정과 LibreYOLO 연동
- [training-logging-design](phase_1/analyses/training-logging-design.md) — 학습 실행과 시도, 재개, 로그, 체크포인트와 MLflow 연결
- [training-naming-plan](phase_1/analyses/training-naming-plan.md) — 스모크·기준선 실행 조회 방법과 2차 검증 기록
- [training-logging-plan](phase_1/analyses/training-logging-plan.md) — 학습 실행 기록 1차 구현과 검증 이력

### 이전 결정
- [adr-0003-training-run-naming](../adr/adr-0003-training-run-naming.md) — 최초 학습 실행 폴더 이름. ADR-0004가 대체
- [adr-0004-short-run-dataset-names](../adr/adr-0004-short-run-dataset-names.md) — 실행명, MLflow experiment, 출처 태그. ADR-0005가 승계
- [adr-0006-mlflow-experiment-names](../adr/adr-0006-mlflow-experiment-names.md) — 보행자 검출 실험 이름과 이전 실행 조회. ADR-0009가 대체

### 객체 검출
- [libreyolo-models](phase_1/analyses/libreyolo-models.md) — 학습 설정 모델 7개와 P2 초기 가중치 준비 방법

### 실험 결과
- [baseline-comparison-e50](phase_1/analyses/baseline-comparison-e50.md) — 모델 5개의 50에폭 학습 결과, 검증 mAP와 연산량

### 실험 관리
- [libreyolo-mlflow](phase_1/analyses/libreyolo-mlflow.md) — LibreYOLO의 MLflow 지원 범위와 도입 당시 검토 기록
- [libreyolo-metrics](phase_1/concepts/libreyolo-metrics.md) — 학습 손실, COCO 지표, 신뢰도 기준값과 지표 별칭

### 원자료
- [libreyolo-model-reference](phase_1/sources/libreyolo-model-reference.md) — LibreYOLO 모델 목록과 PyPI 배포 정보

## Phase 2 — 추론, 평가, API
### 계획
- [phase2-plan](phase_2/analyses/phase2-plan.md) — TASK-01~10의 순서와 완료 조건, 최초 결정과 변경 사항

### 설계
- [eval-inference-architecture](phase_2/analyses/eval-inference-architecture.md) — 추론·평가 공통 실행 절차와 예측, 지표, 비교 결과의 파일 형식
- [inference-api-spec](phase_2/analyses/inference-api-spec.md) — 단일 이미지 검출 요청과 응답, 오류, 모델 수명 (설계 단계)
- [experiment-classification-log-design](phase_2/analyses/experiment-classification-log-design.md) — 실험 분류, 로컬 기록과 MLflow 연결, 설정 차이와 실행 이력

### 결정
- [adr-0009-experiment-classification-and-log-separation](../adr/adr-0009-experiment-classification-and-log-separation.md) — 학습·평가 실험 분리와 스모크 학습의 로컬 기록 (승인)
- [adr-0011-detect-output-hierarchy-and-run-naming](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md) — 검출 실행 폴더 통합과 모델 식별자 순서 (승인)

### 이전 결정
- [adr-0010-local-folder-matches-mlflow-run-name](../adr/adr-0010-local-folder-matches-mlflow-run-name.md) — 로컬 실행 폴더명과 MLflow Run Name 1:1 일치. ADR-0011이 대체

### 평가 기준
- [evaluation-protocol](phase_2/concepts/evaluation-protocol.md) — 가중치 5쌍, 검증·최종 평가 분리, 짝짓기와 지표 계산
- [metadata-schema](phase_2/concepts/metadata-schema.md) — 이미지·정답 상자별 메타데이터, 항목 없음과 값 미상 구분

### 평가 방법
- [quantitative-evaluation](phase_2/concepts/quantitative-evaluation.md) — 정량 평가 방법. 전체·환경별 성능 비교와 검토 대상 선정
- [qualitative-evaluation](phase_2/concepts/qualitative-evaluation.md) — 정성 평가 방법. 사례 선별, 상자 대조, 실패 원인 가설과 검증

### 평가 결과
- [baseline-evaluation-report](phase_2/analyses/baseline-evaluation-report.md) — 가중치 5쌍의 파인튜닝 전후 비교, 검증·최종 평가와 기준 모델 후보
- [error-analysis-strategy](phase_2/analyses/error-analysis-strategy.md) — 라벨 누락과 미검출 사례, 분할 간 중복, 후속 실험 8건

## Phase 3 — vision task 확장
(페이지 없음)
