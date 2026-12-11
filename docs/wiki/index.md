---
version: "0.7.0-draft.16"
---

# Index

위키 전체 카탈로그. 규칙은 `docs/AGENTS.md`의 "목차 구성 지침".
대분류는 **Phase** 기준(공통 / Phase 0~4)이며, 폴더(`phase_N/`)와 같다. Phase 폴더 안의 하위 폴더(`entities/` 등)는 페이지 **종류**를 나타낸다.

## 공통 — 목표, 진행 단계, 요구사항
### 종합
- [overview](overview.md) — 프로젝트 전체 요약. 목표, 진행 상태, 데이터·학습 흐름, 주요 결정, 용어, 읽는 순서

### 요구사항
- [mlflow-tracking-spec](requirements/mlflow-tracking-spec.md) — MLflow 기록 규격. 발행본 `0.3.0`, 스모크·기준선 조회와 시스템 지표를 반영한 초안 `0.4.0-draft.7`
- [baseline-spec](requirements/baseline-spec.md) — 기준선 정의. 기준 모델 후보, 학습·평가 조건, test 지표, Orin Nano 30 fps 측정 조건, 합격 기준 (초안, 일부 미정). 결과 비교는 baseline-comparison-e50

## Phase 0 — 데이터셋 구조, 전처리, 불러오기
### 원본 데이터셋
- [aihub-101-cctv](phase_0/entities/aihub-101-cctv.md) — AI Hub 101 CCTV 교통 데이터. Bbox·Tracking·Segmantation 구조, 라벨 JSON 형식, 수치 (주 데이터셋. Tracking·Segmantation은 Phase 4 후보)
- [aihub-095-accident](phase_0/entities/aihub-095-accident.md) — AI Hub 095 교통사고 영상. mp4와 영상 단위 JSON, 상자 라벨 없음 (Phase 2 추론 확인 영상 후보)
- [aihub-110-child-zone](phase_0/entities/aihub-110-child-zone.md) — AI Hub 110 어린이 보호구역 위험행동. 4K 프레임, VOC XML, MP4 프레임 대응, 현재 파일 수

### 전처리
- [raw-manifest](phase_0/analyses/raw-manifest.md) — 원본 CSV 열, 파일 대응 결과, 110 MP4 프레임 연결, 누락 확인 방법
- [dataset-split-plan](phase_0/analyses/dataset-split-plan.md) — 분할 계획. 장소 단위 분할(`v2`), 배정 도구 비교, 110 촬영 묶음 분할, `detect-person-all` 구성, mini·`v2` 검증 결과 (일부 미정)
- [libreyolo-dataset-formats](phase_0/concepts/libreyolo-dataset-formats.md) — 작업별 라벨, YAML, 파일 구조

### 데이터 관리
- [dvc-tracking](phase_0/entities/dvc-tracking.md) — 기준·혼합·640 축소 데이터셋, 110 추출 프레임, 학습용 YAML, 초기 가중치의 DVC 추적 상태와 기준. 폴더 링크 처리 (초안)

### 결정
- [adr-0001-coco-json-labels](../adr/adr-0001-coco-json-labels.md) — 라벨 형식 COCO JSON, 이미지 복사 없음 (승인)
- [adr-0002-scripts-by-output-stage](../adr/adr-0002-scripts-by-output-stage.md) — 실행 스크립트 산출물 단계 분리, Hydra는 scripts만 (승인)
- [adr-0005-processed-dataset-names](../adr/adr-0005-processed-dataset-names.md) — 가공 데이터셋 기본 이름과 반복 생성 접미사. ADR-0006이 승계
- [adr-0007-video-frames-image-root](../adr/adr-0007-video-frames-image-root.md) — 110 MP4 프레임 추출, 합친 데이터셋의 이미지 루트 링크 (제안)
- [adr-0008-resized-ssd-training-copy](../adr/adr-0008-resized-ssd-training-copy.md) — 학습용 640 축소 복사본, SSD 저장, HDD 읽기 병목 (승인)

## Phase 1 — 학습
### 설계
- [training-architecture](phase_1/analyses/training-architecture.md) — 학습 모듈과 LibreYOLO 연동 구조 (확정)
- [training-logging-design](phase_1/analyses/training-logging-design.md) — 학습 기록 설계. 실행 폴더, 로그, 재개, MLflow 연결. 발행본 `0.2.0`, 스모크 결과 루트를 반영한 초안 `0.3.0-draft.1`
- [training-naming-plan](phase_1/analyses/training-naming-plan.md) — [스모크·기준선 실행 기록 조회 예시](phase_1/analyses/training-naming-plan.md#실제-실행-기록-확인), 2차 구현과 출처 태그 검증 기록(2026-12-06)
- [training-logging-plan](phase_1/analyses/training-logging-plan.md) — 1차 구현 W1~W10과 검증 기록. [W9 결과](phase_1/analyses/training-logging-plan.md#54-실행-결과-2026-12-05)

### 결정
- [adr-0004-short-run-dataset-names](../adr/adr-0004-short-run-dataset-names.md) — 실행명, MLflow experiment, 출처 태그. ADR-0005가 승계
- [adr-0006-mlflow-experiment-names](../adr/adr-0006-mlflow-experiment-names.md) — 보행자 탐지 Experiment 이름과 기존 Run 조회 (승인)

### 객체 검출
- [libreyolo-models](phase_1/analyses/libreyolo-models.md) — 보행자 검출 후보, 설정 모델 7개(`rfdetr-s` 포함), 설치 조건, P2 가중치 옮겨 받기

### 실험 결과
- [baseline-comparison-e50](phase_1/analyses/baseline-comparison-e50.md) — 기준선 50 epoch 5개 모델 비교. val mAP, 파라미터, GFLOPs, epoch 50 하락, val 크기 분포

### 실험 관리
- [libreyolo-mlflow](phase_1/analyses/libreyolo-mlflow.md) — MLflow 지원 여부, MLflowLogger 사용법, 기록 항목, 도입 할 일 (규격 확정)
- [libreyolo-metrics](phase_1/concepts/libreyolo-metrics.md) — 학습 지표의 뜻. 손실, COCO mAP·AR, 640 축소본 크기 구간 주의, `best_conf`, 검증 속도, `precision`·`recall` 별칭 주의

### 원자료
- [libreyolo-model-reference](phase_1/sources/libreyolo-model-reference.md) — LibreYOLO 모델 목록과 PyPI 배포 정보

## Phase 2 — 추론, API
(페이지 없음)

## Phase 3 — 테스트, 평가
(페이지 없음)

## Phase 4 — vision task 확장
(페이지 없음)
