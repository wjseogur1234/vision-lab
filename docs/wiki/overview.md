---
type: overview
tags: []
sources: []
created: 2026-11-16
updated: 2026-11-29
---

# Overview — vision-lab

> [!note] 진행 상태는 2026-11-29 기준이다.

## 프로젝트 목표
LibreYOLO로 vision AI 모델을 학습한다. 첫 과제는 CCTV 보행자 검출이다.

## 진행 단계
- 준비: 프로젝트 구성, 라이브러리 환경
- Phase 0: 데이터셋 구조, 데이터셋 불러오기 구조
- Phase 1: 학습
- Phase 2: 추론, API 설계 (모델이 보여주는 추론 값, 모델 호출)
- Phase 3: 테스트, 평가 (checkpoint에 따른 성능 결과)
- Phase 4: vision task 확장

현재는 Phase 0을 마무리하고 Phase 1을 설계하고 있다.
전체 `aihub101-ped-v2` 데이터셋 생성과 `yolox-s` 1 epoch 학습(`smoke-v2`, 0.37시간)을 확인했다.
Phase 1 학습 구조 설계안을 작성했다. ([training-architecture](phase_1/analyses/training-architecture.md))
MLflow 저장소(compose 서비스 + SQLite), experiment 이름, tag 목록을 정했다. ([libreyolo-mlflow](phase_1/analyses/libreyolo-mlflow.md))
실험 결과는 구현 전까지 `outputs/`에 둔다.

## 현재 이해
- 원본 데이터셋은 3개다: [aihub-101-cctv](phase_0/entities/aihub-101-cctv.md), [aihub-095-accident](phase_0/entities/aihub-095-accident.md), [aihub-110-child-zone](phase_0/entities/aihub-110-child-zone.md).
- 첫 과제에는 [aihub-101-cctv](phase_0/entities/aihub-101-cctv.md) Bbox와 [aihub-110-child-zone](phase_0/entities/aihub-110-child-zone.md)을 쓴다.
- 101 Bbox의 라벨은 이미지 163,913장을 포함한다.
- 110의 사용 절차는 [dataset-split-plan 6절](phase_0/analyses/dataset-split-plan.md#6-ai-hub-110-사용-계획)에 있다.
- `data/raw/`에 데이터셋별 링크가 있다.
- 링크 대상은 `/mnt/data1/downloads/dataset_hdd-8tb/interim/`이다.
- 전처리는 풀려 있는 이미지와 라벨을 읽는다. ([dataset-split-plan](phase_0/analyses/dataset-split-plan.md))
- AI Hub의 공식 구분은 카메라가 겹친다. 장소 단위로 다시 나누기로 했다. (출처: [dataset-split-plan](phase_0/analyses/dataset-split-plan.md))
- 클래스는 `person` 1개다. 라벨은 COCO JSON이다. 이미지는 복사하지 않고 원본 경로를 쓴다.
- 101 Bbox의 JPG 163,901장이 라벨과 1대1로 연결됐다. ([raw-manifest](phase_0/analyses/raw-manifest.md))

## 열린 질문
- `v2` 장소 배정 안 고정, 배경 비율, 카메라별 프레임 상한을 정해야 한다. ([dataset-split-plan 7절](phase_0/analyses/dataset-split-plan.md#7-정해야-할-것))
- 전체 `v2`의 HDD 학습 속도(1 epoch 약 22분)를 유지할지 SSD로 복사할지 정해야 한다. ([dataset-split-plan 8.4절](phase_0/analyses/dataset-split-plan.md#84-전체-v2-검증-결과-2026-11-24))
- Phase 1 설계의 미결 4건(run 이름, 첫 기준 모델, 공통 설정 공유, git 수정 상태 처리)을 정해야 한다. ([training-architecture 12절](phase_1/analyses/training-architecture.md#12-정해야-할-것))
- 101 라벨의 `guideline`이 무엇인지 확인해야 한다. ([aihub-101-cctv 3.3절](phase_0/entities/aihub-101-cctv.md#33-라벨-json-형식))
