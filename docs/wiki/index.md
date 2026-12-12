---
type: overview
version: "0.7.0-draft.27"
tags: [wiki, index]
sources: ["AGENTS.md"]
created: 2026-11-16
updated: 2026-12-12
---

# Index

위키 전체 카탈로그. 규칙은 `docs/AGENTS.md`의 "목차 구성 지침".
대분류는 **Phase** 기준(공통 / Phase 0~3)이며, 폴더(`phase_N/`)와 같다. Phase 폴더 안의 하위 폴더(`entities/` 등)는 페이지 **종류**를 나타낸다.

## 공통 — 목표, 진행 단계, 요구사항
### 종합
- [overview](overview.md) — 프로젝트 전체 요약. 목표, 진행 상태, 데이터·학습 흐름, 주요 결정, 용어, 읽는 순서

### 요구사항
- [mlflow-tracking-spec](requirements/mlflow-tracking-spec.md) — MLflow 기록 규격. 발행본 `0.3.0`. 초안 `0.5.0-draft.4`: ADR-0009 반영(`train`/`eval` Experiment 분리, `smoke` 로컬 전용, 구조화 Run Name, 9축 Taxonomy, Config Diff, 네이티브 Dataset·Model)
- [baseline-spec](requirements/baseline-spec.md) — 기준선 정의. 기준 모델 후보, 학습·평가 조건, test 지표, Orin Nano 30 fps 측정 조건, 합격 기준 (초안, 일부 미정). 결과 비교는 baseline-comparison-e50
- [evaluation-spec](requirements/evaluation-spec.md) — 추론·평가 시스템 요구사항. 데이터 검증, 메타데이터, 추론, 정량·slice·정성 평가, 실험 기록, API의 기능·비기능 요구사항 (초안). 기준 모델과 합격 기준은 baseline-spec

## Phase 0 — 데이터셋 구조, 전처리, 불러오기
### 원본 데이터셋
- [aihub-101-cctv](phase_0/entities/aihub-101-cctv.md) — AI Hub 101 CCTV 교통 데이터. Bbox·Tracking·Segmantation 구조, 라벨 JSON 형식, 수치 (주 데이터셋. Tracking·Segmantation은 Phase 3 후보)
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
- [training-logging-design](phase_1/analyses/training-logging-design.md) — 학습 기록 설계. 실행 폴더, 로그, 재개, MLflow 연결. 발행본 `0.2.0`, 초안 `0.3.0-draft.2`. [현재 학습·스모크 설정](overview.md#51-실행)
- [training-naming-plan](phase_1/analyses/training-naming-plan.md) — [스모크·기준선 실행 기록 조회 예시](phase_1/analyses/training-naming-plan.md#실제-실행-기록-확인), 2차 구현과 출처 태그 검증 기록(2026-12-06)
- [training-logging-plan](phase_1/analyses/training-logging-plan.md) — 1차 구현 W1~W10과 검증 기록. [W9 결과](phase_1/analyses/training-logging-plan.md#54-실행-결과-2026-12-05)

### 결정
- [adr-0004-short-run-dataset-names](../adr/adr-0004-short-run-dataset-names.md) — 실행명, MLflow experiment, 출처 태그. ADR-0005가 승계
- [adr-0006-mlflow-experiment-names](../adr/adr-0006-mlflow-experiment-names.md) — 보행자 탐지 Experiment 이름과 기존 Run 조회. ADR-0009가 대체

### 객체 검출
- [libreyolo-models](phase_1/analyses/libreyolo-models.md) — 보행자 검출 후보, 설정 모델 7개(`rfdetr-s` 포함), 설치 조건, P2 가중치 옮겨 받기

### 실험 결과
- [baseline-comparison-e50](phase_1/analyses/baseline-comparison-e50.md) — 기준선 50 epoch 5개 모델 비교. val mAP, 파라미터, GFLOPs, epoch 50 하락, val 크기 분포

### 실험 관리
- [libreyolo-mlflow](phase_1/analyses/libreyolo-mlflow.md) — MLflow 지원 여부, MLflowLogger 사용법, 기록 항목, 도입 할 일 (규격 확정)
- [libreyolo-metrics](phase_1/concepts/libreyolo-metrics.md) — 학습 지표의 뜻. 손실, COCO mAP·AR, 640 축소본 크기 구간 주의, `best_conf`, 검증 속도, `precision`·`recall` 별칭 주의

### 원자료
- [libreyolo-model-reference](phase_1/sources/libreyolo-model-reference.md) — LibreYOLO 모델 목록과 PyPI 배포 정보

## Phase 2 — 추론, 평가, API
### 계획
- [phase2-plan](phase_2/analyses/phase2-plan.md) — Phase 2 통합 계획. 결정 1A~7A, 실행 순서(09a 조정), TASK-01~10 분해와 완료 조건, 문서 목록 (초안)

### 설계
- [eval-inference-architecture](phase_2/analyses/eval-inference-architecture.md) — 추론·평가 구조. 모듈 책임과 의존 관계, 데이터 흐름, 파일 형식(모델 레지스트리, `predictions.jsonl`, 평가 실행 폴더), LibreYOLO 연동 지점 (초안)
- [inference-api-spec](phase_2/analyses/inference-api-spec.md) — 추론 API 설계. 엔드포인트, 요청·응답, 오류, 모델 수명, 컨테이너 연동. 구현·배포 전 (초안)
- [experiment-classification-log-design](phase_2/analyses/experiment-classification-log-design.md) — 실험 분류·로그 계층 분리 설계 (`0.1.0` 승인). 9축 Taxonomy, `train`/`eval` 분리(`smoke` 로컬 전용), 접두사·구조화 Run Name, Tag 스키마, MLflow 네이티브 Dataset·Model, 6종 로그 SoT, 계보, Config Diff

### 결정
- [adr-0009-experiment-classification-and-log-separation](../adr/adr-0009-experiment-classification-and-log-separation.md) — `train`/`eval` Experiment 분리(`smoke` 로컬 전용), 접두사 폴더·구조화 Run Name, 9축 Taxonomy·Config Diff, MLflow 네이티브 Dataset·Model 연동 (승인)
- [adr-0010-local-folder-matches-mlflow-run-name](../adr/adr-0010-local-folder-matches-mlflow-run-name.md) — 로컬 실행 폴더명과 MLflow Run Name 1:1 일치. ADR-0011이 대체
- [adr-0011-detect-output-hierarchy-and-run-naming](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md) — `outputs/runs/detect/{train,eval,infer,smoke,valid}/` 통합, `run-NNN` 접두사·모델 우선 명명 (승인)

### 평가 기준
- [evaluation-protocol](phase_2/concepts/evaluation-protocol.md) — 평가 프로토콜. 모델 역할 4개, 기준·학습 가중치 5쌍, val·test 정책, 고정 평가 조건, 짝짓기와 고정 기준값, 지연 측정, 비교 규칙 (초안)
- [metadata-schema](phase_2/concepts/metadata-schema.md) — 메타데이터 스키마. 이미지·객체 표, 출처(`source`·`derived`·`inferred`), `missing`·`unknown` 구분, `density` 경계 (초안)

### 평가 결과
- [baseline-evaluation-report](phase_2/analyses/baseline-evaluation-report.md) — Phase 2 기준 평가 보고서. 데이터 검증(110 중복 35그룹), 메타데이터 분포, val·회귀·slice·최종 test 결과, 모델 5종의 파인튜닝 개선 폭, `current_best` 후보 (초안)
- [error-analysis-strategy](phase_2/analyses/error-analysis-strategy.md) — Phase 2 오류 분석·개선 전략. val 육안 정성 사례, P0~P2 개선 전략 8건과 실험 설계 (초안)

## Phase 3 — vision task 확장
(페이지 없음)
