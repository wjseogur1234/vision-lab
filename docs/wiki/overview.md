---
type: overview
version: "0.9.1"
tags: [overview]
sources:
  - ../configs/detection.yaml
  - ../configs/train/train.yaml
  - ../data/registry/datasets.yaml
created: 2026-11-16
updated: 2027-01-01
---

# Overview — vision-lab

vision-lab은 CCTV 영상에서 보행자의 위치를 찾는다.
AI Hub 101과 110의 사람 상자를 한 클래스로 합친다.
같은 검증 이미지에서 모델별 미검출과 오검출을 비교한다.

> [!note] 갱신됨 (2026-12-24)
> [혼합·110 전용 v2 평가](records/experiments/detection-v2-results.md) 32건과 비교 22건을 마쳤다.
> 혼합 검증에서 YOLO9-P2-S의 F1과 D-FINE-S의 재현율이 가장 높았다.
> 두 모델이 다르게 판정한 장면을 검수한다.
> [이전 이름 대응표](records/datasets/dataset-migration-results.md)에서 기존 실험의 입력을 찾는다.

기존 모델을 검증하려면 [가중치 평가 순서](#기존-가중치로-평가할-때)를 따른다.
새로 학습하려면 [원본부터 학습까지](#원자료에서-학습할-때)를 본다.
`person`은 문맥에 따라 [클래스](GLOSSARY.md#검출-대상과-라벨) 또는 [데이터셋](GLOSSARY.md#가공-데이터셋)을 뜻한다.

## 1. 한눈에 보기

| 항목 | 내용 |
|---|---|
| 목표 | LibreYOLO로 vision AI 모델을 학습한다 |
| 첫 과제 | CCTV 영상에서 보행자를 검출한다 |
| 학습 데이터 | AI Hub 101 단독 또는 101·110 혼합. 모델 5종 비교에는 혼합 데이터셋을 썼다 |
| 클래스 | 사람(`person`) 1개. `person` 데이터셋은 101만 포함한다 |
| 라벨 형식 | COCO JSON. 해상도 축소본은 이미지와 상자를 함께 줄인다 |
| 분할 기준 | 101은 장소, 110은 촬영 묶음. 양성 이미지 수 기준 목표는 train 70%, val 30% |
| 기준 모델 | 미정. 후보 `yolo9_p2-s`, `dfine-s` ([baseline-spec](plans/phase_1/baseline/baseline-spec.md)). 기본 학습 설정은 `yolox-s` |
| 실험 기록 | MLflow에서 작업과 데이터셋으로 묶고, 시각과 ID로 실행을 찾는다 |
| 이미지 검수 | [FiftyOne val 모드](../../README.md#val-평가와-비교-자동-연결)에서 검증 이미지와 정답, 메타데이터를 본다. 연결한 실행은 모델별 예측과 오류를 함께 본다 |
| 데이터 버전 | DVC로 가공 데이터와 가중치를 추적한다 |
| 실행 환경 | Docker `lab`에서 학습·평가, `fiftyone`에서 검수, `mlflow`에서 실험 기록 조회 |

## 2. 진행 단계

| 단계 | 다루는 것 | 상태 |
|---|---|---|
| 준비 | 프로젝트 구성, Docker 환경 | 완료 |
| Phase 0 | 데이터셋 구조, 전처리, 불러오기 | 거의 완료. 분할 안 최종 검토가 남았다 |
| Phase 1 | 학습, 실험 관리 | 5종 모두 50에폭에서 100에폭까지 연장 완료. 대표 모델 선정 대기 |
| Phase 2 | 추론, 평가 검증, 체크포인트 비교, API 설계 | v2 정량 평가와 비교를 마쳤다. 오류 사례 검수가 남았다. [v2 평가 결과](records/experiments/detection-v2-results.md) · [API 설계](plans/phase_2/inference/inference-api-spec.md) |
| Phase 3 | vision task 확장 (Tracking, Segmentation) | 시작 전 |

<details>
<summary>이전 실험을 재현할 때 확인할 이력과 당시 경로</summary>

아래 스크립트 이름과 데이터셋 이름은 실행 당시 기준이다.
새 실행에는 [현재 명령](../../README.md#학습)을 쓴다.

- 전체 `aihub101-ped-v2` 데이터셋을 만들었다.
- `person-v3`의 분할별 집계가 v2와 일치했다. 기준 데이터와 학습용 YAML을 DVC에 등록했다. [2차 구현과 검증](plans/phase_1/tracking/training-naming-plan.md)
- `yolox-s`로 1 epoch 학습을 확인했다(`smoke-v2`, 약 22분).
- `scripts/training/train.py`로 mini 1 epoch 학습을 마쳤다(`yolox-s_aihub101-ped-mini`, 2026-11-29).
- 101·110 혼합 `detect-person-all`(100,279장)을 만들었다. mini로 1 epoch 스모크를 마쳤다(2026-12-07).
- SSD에 저장할 640×360 해상도 축소본 `detect-person-all-640`(100,279장)을 만들고 DVC에 등록했다(2026-12-07). [ADR-0008](specs/adr/adr-0008-resized-ssd-training-copy.md)
- `yolo9_p2-s`가 `yolo9-s` 가중치를 옮겨 받아 1 epoch 스모크를 마쳤다(2026-12-08). [libreyolo-models](records/libreyolo/libreyolo-models.md#yolo9_p2-s-가중치-옮겨-받기)
- `rfdetr-s` 학습 설정과 의존성(`rfdetr-train`, `torch-hungarian`, C 컴파일러)을 추가했다(2026-12-09~10).
- 2026-12-08~10에 시작한 혼합 학습 5건을 12월 13~15일에 100에폭까지 연장했다.
  [학습 비교표](records/experiments/baseline-comparison-e50.md#1-요약)는 기존 val 기준이다.
  YOLOX-S·YOLO9-S·P2의 최고점은 80~90에폭으로 바뀌었다.
  D-FINE-S·RF-DETR-S의 최고점은 30에폭이다.
- [기준선 그룹](http://127.0.0.1:5000/#/experiments/9)은 `train_mix-legacy`이다.
  [첫 50에폭 비교](records/experiments/baseline-evaluation-report.md#평가에-사용할-체크포인트)는 첫 50에폭의 최고점 `weights/best-epoch-0050.pt`를 사용한다.
  [DVC](specs/data/dvc-tracking.md#1-추적-대상)에는 외부 원본 4개와 최고점·종료본 각 5개를 등록했다.
- Phase 2 계획과 결정 7건(Run 이름, MLflow tag, 모델 역할, 사전 학습 모델 범위, val·test 정책, 고정 기준값, 메타데이터 범위)을 사용자가 승인했다(2026-12-11). [phase2-plan 2절](plans/phase_2/roadmap/phase2-plan.md#2-확정한-결정-2026-12-11-사용자-승인)
- 기존 3분할에서 모델 4종의 파인튜닝 전후를 비교했다. [v2 정량 평가와 오류 분석](records/experiments/detection-v2-results.md)은 5종의 대표 가중치를 비교한다.
  [P2 비교](records/experiments/baseline-evaluation-report.md#7-yolo9-s와-yolo9-p2-s-비교)는 학습한 YOLO9-S를 기준으로 삼았다.
  [모델별 파인튜닝 전후 비교](records/experiments/baseline-evaluation-report.md#6-모델별-파인튜닝-전후-비교)

</details>

## 3. 전체 흐름

### 데이터셋에서 검수 화면까지

```mermaid
flowchart TB
    A["data/raw<br/>외부 원본"] -->|전처리| B["data/processed/raw<br/>전체 가공본"]
    B -->|UID와 분할 확인| D["data/registry<br/>등록 상태와 입력 이력"]
    D --> K["data/processed/catalog<br/>계보와 관련 실행"]
    B -->|학습 또는 기존 가중치 평가| W["outputs/workspace/detect<br/>실행별 작업 폴더"]
    W -->|게시| M["MLflow<br/>지표와 결과 파일"]
    M -->|실행 색인| K
    M -->|신규 또는 직접 선택한 과거 실행| V["val 검증<br/>UID · 분할 · 결과 파일"]
    B -->|이미지 · 정답 · 메타데이터| F["FiftyOne<br/>모델별 필터와 비교 뷰"]
    V -->|검증 통과| F
    F -->|검증본과 뷰 목록| K
```

[카탈로그](../../data/processed/catalog/README.md)에서 가공본의 계보와 관련 실행을 찾는다.
`data/processed/smoke/`는 동작 확인용 표본이다.
[데이터셋 등록 규격](specs/data/dataset-identity.md#64-실행-인덱스와-검수-등록)에서 검수 화면 이름을 확인한다.

### 기존 가중치로 평가할 때

1. 평가할 체크포인트와 검증 분할을 고정한다.
2. [기존 가중치 평가](../../README.md#기존-가중치-평가)를 모델별로 실행한다.
3. 같은 조건의 평가 두 건을 [비교](../../README.md#두-평가-실행-비교)한다.
4. 전체 점수의 차이를 확인한 뒤 같은 이미지에서 미검출과 오검출을 대조한다.

새 학습은 필요 없다. 독립 test가 없으므로 결과는 검증 성능으로 보고한다.

### 원자료에서 학습할 때

[전처리 명령](../../README.md#원본에서-새로-만들기)은 프로젝트 루트에서 실행한다.
110의 MP4는 필요할 때 프레임을 추출한다. 해상도 축소는 선택 사항이다.

```mermaid
flowchart LR
    subgraph HDD[HDD]
      RAW[(원본 데이터<br/>RAW_DATA_DIR)]
    end
    RAW -.링크.-> DR[data/raw/]
    DR --> M[build_raw_manifest]
    M --> MI[data/interim/<br/>raw-manifests/]
    MI --> SP[propose_splits]
    SP --> SY[configs/prep/splits/<br/>*.splits.yaml<br/>사람이 검토]
    SY --> EX[extract_child_frames<br/>110 MP4만]
    DR --> EX
    EX --> FR[data/processed/raw/<br/>aihub110-frames-v1/]
    SY --> BC[build_coco]
    MI --> BC
    FR --> BC
    BC --> PD[data/processed/raw/&lt;이름&gt;/<br/>configs/data/&lt;이름&gt;.yaml]
    PD --> RS[resize_dataset<br/>선택]
    RS --> PR[data/processed/raw/&lt;릴리스 이름&gt;/<br/>SSD 해상도 축소본]
    PD --> TR[train]
    PR --> TR
    DR --> TR
    TR --> OUT[outputs/workspace/detect/&lt;timestamp&gt;/]
```

## 4. 데이터

### 4.1 원본 데이터셋

| 데이터셋 | 내용 | 쓰임 |
|---|---|---|
| [aihub-101-cctv](records/datasets/aihub-101-cctv.md) | 시내도로 CCTV. Bbox, Tracking, Segmentation | Bbox는 학습에 쓴다. 나머지는 Phase 3 후보 |
| [aihub-110-child-zone](records/datasets/aihub-110-child-zone.md) | 어린이 보호구역 CCTV. 4K 프레임, VOC XML, MP4 | `detect-person-all`에 넣었다. 영상 371개, 영상마다 38장 |
| [aihub-095-accident](records/datasets/aihub-095-accident.md) | 교통사고 영상. 상자 라벨 없음 | 학습에 쓰지 않는다. Phase 2 확인 영상 후보 |

- 원본은 `RAW_DATA_DIR`에 있다. 컨테이너에 읽기 전용으로 연결된다.
- `data/raw/` 아래 항목은 심볼릭 링크다. 직접 마운트하면 학습 시작이 느리다.
- 101 Bbox 라벨에는 이미지 163,913장이 있다(라벨 기준).
- 그중 JPG 163,901장이 라벨과 1대1로 연결됐다(파일 기준).

### 4.2 분할

2026-12-20부터 기본값은 train과 val이다.
기존 train을 유지하고 val과 test를 합쳤다.
[전환 방법](../../README.md#기존-3분할에서-전환) · [평가 규칙](specs/evaluation/evaluation-protocol.md#4-val과-test)

| 현재 데이터셋 | train | 통합 val | 용도 |
|---|---:|---:|---|
| `aihub101-person-s2-location-v1` | 60,326장 | 25,855장 | 학습 기본값 |
| `detect-person-all-640-2split` | 70,169장 | 30,110장 | 분할 중복 보류 |
| `aihub110-person-100k-long640-s2-v1` | 70,000장 | 30,000장 | 110 선별 전 |
| `multisource-person-long640-filtered-s2-v1` | 70,169장 | 29,730장 | 기본 평가·비교 |
| `aihub110-person-100k-long640-filtered-s2-v1` | 70,000장 | 27,389장 | 110 전용 평가 |
| `aihub110-person-100k-long640-reviewed-s2-v2` | 70,000장 | 27,389장 | 110 학습 라벨 보정 |

수량은 [등록 목록](../../data/registry/datasets.yaml)과 [기존 검증 결과](records/experiments/baseline-evaluation-report.md#2분할-v2-검증-결과)를 따른다.
이전 보고서의 v2는 두 `filtered-s2-v1` 구성을 가리킨다.
[표준 이름 읽기](GLOSSARY.md#표준-이름-읽기) · [기존 이름과 현재 경로](records/datasets/dataset-migration-results.md#1-이전-이름과-현재-폴더)

기존 혼합 640에는 분할 간 중복 27그룹이 있었다.
평가용 v2에서는 중복 영상과 연결된 검증 촬영 묶음을 제외했다.
[두 검증셋의 110 표본](records/experiments/baseline-evaluation-report.md#두-검증셋의-110-표본-중복) 중 2,661장이 같다.
같은 영상을 공유하므로 검증셋별 결과를 따로 보고한다.
기존 학습 기록과 가중치는 유지했다.
`person-2split`은 101 장소별 2분할의 이전 이름이다.
[검증 결과와 한계](records/experiments/baseline-evaluation-report.md#2분할-v2-검증-결과)

#### 기존 3분할 기록

[101 단독 3분할](plans/phase_0/data/dataset-split-plan.md#84-전체-v2-검증-결과-2026-11-24)은 장소별로 나눴다.
원본 Training과 Validation에 같은 카메라가 포함되기 때문이다.
[혼합 3분할](plans/phase_0/data/dataset-split-plan.md#64-detect-person-all-구성)은 101 장소를 다시 배정했다.
110의 같은 시각 A·B 카메라는 한 묶음이다.
[분할 간 동일 이미지 27쌍](records/experiments/baseline-evaluation-report.md#2-데이터-품질-검증과-메타데이터)이 있어 현재 검증에는 2분할을 쓴다.

### 4.3 저장 방식

원본과 가공본의 저장 관계는 아래와 같다. v2의 표본 수는 [분할 표](#42-분할)를 참조한다.

| 데이터셋 | 출처 | 이미지 수 | 이미지 저장 위치 | 주 용도 |
|---|---|---:|---|---|
| `aihub101-person-s3-location-v1` | AI Hub 101 | 86,181장 | HDD (`data/raw/` 링크) | 이전 `person` 3분할 |
| `detect-person-all` | AI Hub 101 + 110 | 100,279장 | HDD 원본 + SSD 110 프레임 (`images/` 링크) | 101·110 혼합 원본 해상도 |
| `detect-person-all-640` | `detect-person-all` 해상도 축소 | 100,279장 | SSD (`images/` 640×360 복사본) | 기존 학습 5건의 입력 ([ADR-0008](specs/adr/adr-0008-resized-ssd-training-copy.md)) |
| `aihub110-person-100k-long640-s3-v1` | 110 전용 | 100,000장 | SSD (긴 변 상한 640) | 110 전용 v2의 이미지 원본 |

두 640 v2 가공본은 각각 원본 640 데이터셋의 `images/`를 공유한다.
COCO의 `file_name`은 이미지 루트 기준 상대 경로다. 101 단독은 `data/raw/`를 기준으로 한다.
MP4만 있는 110 영상의 추출본은 `data/processed/raw/aihub110-frames-v1/`에 있다.
[복원 절차](specs/data/dvc-tracking.md#복구-순서)에서 공유 이미지와 가중치를 확인한다.

## 5. 학습

### 5.1 실행

| 실행 목적 | 설정 | 데이터, 에폭 | 로컬 결과 루트 | 기본 추적 |
|---|---|---|---|---|
| 스모크 학습 | `experiment=smoke` | 직접 생성한 표본, 1에폭 | `outputs/workspace/detect/` | `none`. 서버가 필요 없다 |
| 기준선 학습 | `experiment=baseline` | `aihub101-person-s2-location-v1`, 기본 100에폭 | `outputs/workspace/detect/` | `mlflow` |
| [P2 기준 가중치 생성](../../configs/train/experiment/p2_baseline.yaml) | `experiment=p2_baseline` | `detect-person-all-640-2split`, 0에폭 | `outputs/workspace/detect/` | `none` |

[학습](../../README.md#학습) 전에 스모크 표본을 직접 만든다.
`p2_baseline`은 가중치 이식 직후의 상태다. 학습을 진행한 모델과 구분한다.
[중단한 학습 재개](../../README.md#중단한-학습-재개)는 기존 Run에 이어 쓴다.

### 5.2 결과와 기록

| 확인할 내용 | 확인 위치 |
|---|---|
| 학습이 어디까지 진행됐나 | 실행 폴더의 `progress.json`과 `weights/` |
| 어떤 가중치를 평가하고 비교했나 | [RF-DETR-S 50·100에폭 예시](specs/tracking/experiment-classification-log-design.md#rf-detr-s-50에폭과-100에폭-비교) |
| 어떤 이미지를 놓쳤나 | FiftyOne의 [모델별 오류 필터](specs/evaluation/qualitative-evaluation.md#모델별-라벨과-오류-필터) |

기존 혼합 학습 5건은 완료됐지만 분할 간 이미지가 겹친다.
[실행 상태와 입력 검증 결과](specs/tracking/ssot-spec.md#3-값이-다를-때의-판단-순서)를 구분한다.

### 5.3 확인한 성능

[학습 중 검증 결과](records/experiments/baseline-comparison-e50.md)와 [과거 3분할 평가](records/experiments/baseline-evaluation-report.md#기존-3분할-실험)를 구분한다.
[v2 정량 평가와 오류 분석](records/experiments/detection-v2-results.md)에서 혼합 검증셋의 F1은 YOLO9-P2-S, 재현율은 D-FINE-S가 가장 높았다. 모델 5종 모두 최소 기준에 미달했다.
아래 표는 초기 동작 확인 기록이다.

| 실행 | 데이터 | epoch | val mAP50 | val mAP50-95 | 시간 |
|---|---|---:|---:|---:|---|
| `smoke-mini` | mini | 1 | 0.445 | 0.212 | 약 72초 |
| `yolox-s_aihub101-ped-mini` | mini | 1 | 0.429 | 0.183 | 약 107초 |
| `smoke-v2` | `v2` 전체 | 1 | 0.351 | 0.176 | 약 22분 |

- 세 값은 동작 확인용이다. 성능 비교에 쓰지 않는다.
- `smoke-mini`는 MLflow 연동 전 실행이다. 결과 폴더는 지금 없다.
- `yolox-s_aihub101-ped-mini`는 `scripts/training/train.py`로 실행했다. 당시 MLflow에 기록했다. 현재 운영 실험의 학습 목록에서는 제외됐다.
- 초기 스모크 학습의 `mAP_small`은 약 0.03이었다.
- [학습 지표](records/libreyolo/libreyolo-metrics.md)의 `metrics/precision`과 `metrics/recall`은 각각 `mAP50-95`와 `AR100`의 별칭이다.
- HDD 원본에서 읽으면 100 epoch에 약 37시간이 걸린다. 그래서 SSD 해상도 축소본으로 학습한다. ([ADR-0008](specs/adr/adr-0008-resized-ssd-training-copy.md))
- 출처: [dataset-split-plan 8절](plans/phase_0/data/dataset-split-plan.md#8-mini-검증-결과-2026-11-24)

## 6. 주요 결정

| 결정 | 근거 문서 |
|---|---|
| 101은 장소 단위 분할 | [dataset-split-plan 3절](plans/phase_0/data/dataset-split-plan.md#3-분할-방법-비교) |
| 클래스 `person` 1개 | [dataset-split-plan 5.2절](plans/phase_0/data/dataset-split-plan.md#52-거르는-기준) |
| 원본 해상도는 COCO JSON과 이미지 링크 사용 | [ADR-0001](specs/adr/adr-0001-coco-json-labels.md) |
| 110은 촬영 묶음 단위 분할, 영상마다 38장 | [dataset-split-plan 6.1절](plans/phase_0/data/dataset-split-plan.md#61-촬영-묶음-단위-분할) |
| 110 MP4 프레임 추출, 합친 데이터셋의 이미지 루트 링크 (제안) | [ADR-0007](specs/adr/adr-0007-video-frames-image-root.md) |
| 학습용 해상도 축소본(640×360)은 SSD에 둔다 | [ADR-0008](specs/adr/adr-0008-resized-ssd-training-copy.md) |
| 장소 배정은 지역 탐색 유지. sklearn 분할은 쓰지 않음 | [dataset-split-plan 4.4절](plans/phase_0/data/dataset-split-plan.md#44-배정-도구-비교-2026-12-07) |
| 전처리 스크립트는 산출물 단계별 | [ADR-0002](specs/adr/adr-0002-scripts-by-output-stage.md) |
| 작업·데이터셋으로 실험을 묶고 실행 시각으로 구분 | [실험명과 실행명](specs/tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙) · [ADR-0014](specs/adr/adr-0014-task-first-experiments.md#결정) |
| 데이터셋의 출처·구성·릴리스와 생성 작업 ID를 구분한다 | [ADR-0013](specs/adr/adr-0013-dataset-release-identity.md) |
| MLflow 서버 + SQLite, `forkserver` worker | [training-architecture 10절](specs/training/training-architecture.md#10-libreyolo-연동-지점) |
| git 수정 상태여도 학습 허용, tag로 기록 | [mlflow-tracking-spec 5.2절](specs/tracking/mlflow-tracking-spec.md#52-필수-tags) |

## 7. 열린 질문

- 기준 모델과 Orin Nano 측정 조건을 정해야 한다. [최소 성능 기준 제안](plans/phase_2/evaluation/evaluation-spec.md#31-잔존보행자-vision-ai-최소-성능-기준-제안)도 확정해야 한다. ([baseline-spec 7절](plans/phase_1/baseline/baseline-spec.md#7-정해야-할-것))
- [특이도 납품 목표](plans/phase_2/evaluation/evaluation-spec.md#32-최종-솔루션-특이도-평가-perf-004)는 현장별 정상 신호 주기 수와 허용 오경보 주기 수로 정한다.
- 향후 101 단독 실험의 장소 배정안을 검토한다. ([dataset-split-plan 7절](plans/phase_0/data/dataset-split-plan.md#7-정해야-할-것))
- 배경 비율(현재 10%)과 카메라별 프레임 상한을 정해야 한다.
- 101 단독 학습과 101·110 혼합 학습의 결과를 비교해야 한다.
- [110 전용 v2에는 배경 이미지가 없다](records/experiments/baseline-evaluation-report.md#메타데이터와-배경-오검출). 혼합 v2의 110 배경 158장 외에 추가 자료가 필요한지 검토한다.
- [분할 중복이 있는 혼합본 4개](records/datasets/dataset-migration-results.md#2-기존-이름을-유지한-혼합본)는 기존 실험과 공유 이미지 경로를 보존한다. 새 릴리스가 필요하면 중복을 해소한 뒤 별도로 발급한다.
- DVC 원격 저장소를 정해야 한다.
- 101 라벨의 `guideline`이 무엇인지 확인해야 한다. ([aihub-101-cctv 3.3절](records/datasets/aihub-101-cctv.md#33-라벨-json-형식))

## 8. 용어

[vision-lab 용어집](GLOSSARY.md)에서 데이터, 학습, 추론, 평가 용어를 확인한다.

## 9. 읽는 순서

[위키 목차](index.md)에서 현재 구현은 스펙, 측정한 수치는 기록, 후속 작업은 계획을 연다.
