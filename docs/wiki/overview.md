---
type: overview
version: "0.9.0"
tags: [overview]
sources: ["wiki/specs/tracking/ssot-spec.md", "wiki/specs/adr/adr-0014-task-first-experiments.md", "wiki/specs/tracking/experiment-classification-log-design.md", "wiki/specs/adr/adr-0012-experiment-and-run-identity.md", "wiki/plans/phase_0/data/dataset-split-plan.md", "wiki/specs/training/training-architecture.md", "wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/specs/adr/adr-0004-short-run-dataset-names.md", "wiki/specs/adr/adr-0006-mlflow-experiment-names.md", "wiki/specs/adr/adr-0007-video-frames-image-root.md", "wiki/specs/adr/adr-0008-resized-ssd-training-copy.md", "wiki/plans/phase_2/roadmap/phase2-plan.md", "wiki/records/experiments/baseline-evaluation-report.md", "wiki/specs/adr/adr-0009-experiment-classification-and-log-separation.md", "wiki/specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md", "wiki/GLOSSARY.md", "wiki/records/experiments/baseline-comparison-e50.md", "wiki/records/datasets/dataset-migration-results.md", "wiki/records/experiments/detection-v2-results.md", "wiki/specs/adr/adr-0013-dataset-release-identity.md", "../configs/train/train.yaml", "../configs/detection.yaml"]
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

| 순서 | 확인할 일 | 기준 문서 |
|---|---|---|
| 1 | [실행 색인](plans/phase_1/tracking/training-naming-plan.md#실제-실행-기록-확인)에서 모델을 찾고 첫 50에폭 최고점을 확인한다 | [평가용 가중치](records/experiments/baseline-evaluation-report.md#평가에-사용할-체크포인트) |
| 2 | DVC 버전과 라벨 해시를 대조한다. [메타데이터를 고정](specs/data/metadata-schema.md#비교할-메타데이터-고정)한다 | [v2 데이터 검사](records/experiments/baseline-evaluation-report.md#2분할-v2-검증-결과) |
| 3 | 모델별로 추론과 평가를 한 번에 수행한다. 전체 지표와 이미지별 합계를 대조한다 | [평가 실행](../../README.md#검증과-평가-기록) · [정량 평가](specs/evaluation/quantitative-evaluation.md) |
| 4 | [자동 검사와 수동 확인](specs/evaluation/evaluation-protocol.md#10-비교-규칙)을 마치고 두 평가를 비교한다. 변화량은 B에서 A를 뺀다 | [비교 명령](../../README.md#두-평가-실행-비교) · [MLflow 기록](specs/tracking/mlflow-tracking-spec.md#8-비교-run) |
| 5 | 출처·시간대별 표본을 확인하고 같은 이미지의 판정을 검토한다 | [메타데이터](specs/data/metadata-schema.md) · [정성 평가](specs/evaluation/qualitative-evaluation.md) |

새 학습은 필요 없다. 독립 test가 없으므로 결과는 검증 성능으로 보고한다.
[모델 내보내기](../../README.md#추론용-모델-내보내기)는 별도 작업이다. 서빙과 기기 최적화는 보류했다.

### 원자료에서 학습할 때

[환경 구성](../../README.md#환경-구성)을 마친 뒤 프로젝트 루트에서 시작한다.
[실행 명령](../../README.md#원본에서-새로-만들기)은 단계별로 나뉜다.
[ADR-0002](specs/adr/adr-0002-scripts-by-output-stage.md)에 분리한 이유가 있다.
4단계는 MP4만 있을 때, 6단계는 해상도를 줄일 때 실행한다.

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

| 순서 | 작업 또는 스크립트 | 만드는 것 | 자세한 문서 |
|---|---|---|---|
| 1 | [원본 연결](../../README.md#환경-구성) | `data/raw/<데이터셋>` 심볼릭 링크 | [aihub-101-cctv](records/datasets/aihub-101-cctv.md) |
| 2 | `scripts/data/build_raw_manifest.py` | 원본과 라벨의 대응표 | [raw-manifest](specs/data/raw-manifest.md) |
| 3 | `scripts/data/propose_splits.py` | 장소별 분할 안 | [dataset-split-plan 4절](plans/phase_0/data/dataset-split-plan.md#4-분할-절차) |
| 4 | `scripts/data/extract_child_frames.py` | 110 MP4에서 뽑은 JPG. MP4만 있는 영상에 쓴다 | [ADR-0007](specs/adr/adr-0007-video-frames-image-root.md) |
| 5 | `scripts/data/build_coco.py` | COCO JSON과 데이터셋 YAML | [dataset-split-plan 5절](plans/phase_0/data/dataset-split-plan.md#5-데이터셋-만들기) |
| 6 | `scripts/data/resize_dataset.py` | 긴 변 상한을 적용한 축소본과 데이터셋 YAML. SSD에 둔다 | [ADR-0008](specs/adr/adr-0008-resized-ssd-training-copy.md) |
| 7 | `scripts/train/run_training.py` | 실행 기록, 가중치, 지표. 추적을 켜면 MLflow에도 기록 | [training-architecture](specs/training/training-architecture.md) |

Hydra 스크립트(2, 3, 5, 7번)는 `docker compose run --rm lab python <스크립트> [키=값 ...]` 형식으로 실행한다.
4번과 6번은 `--옵션 값` 형식으로 실행한다. 예: `--source detect-person-all --name detect-person-all-640`.
이미지를 읽는 경로: [training-architecture 8절](specs/training/training-architecture.md#8-데이터-흐름)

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

AI Hub 101의 원본 Validation 카메라는 모두 Training에도 있다.
같은 배경이 반복되면 검증 점수가 부풀려질 수 있다.
그래서 101은 장소 단위로 다시 나눈다.
같은 장소의 이미지는 한 분할에만 들어간다.

아래 표는 101 단독 데이터셋의 `v2` 분할이다.
집계 출처는 `data/processed/raw/person/metadata.yaml`이다.

| 분할 | 장소 | 이미지 | 그중 배경 이미지 |
|---|---:|---:|---:|
| train | 25곳 | 60,326장 | 6,033장 |
| val | 6곳 | 12,928장 | 1,293장 |
| test | 6곳 | 12,927장 | 1,293장 |

- 101의 각 분할에서 [배경 이미지](GLOSSARY.md#검출-대상과-라벨)의 목표 비율은 10%다.
- 기존 test는 최종 평가에 사용했다.
- 자세한 배정 표: [dataset-split-plan 4.1절](plans/phase_0/data/dataset-split-plan.md#41-배정-안-v2-검토-전)

`detect-person-all`은 101과 110을 합친 데이터셋이다. 전체 100,279장이다.

| 분할 | 101 장소 | 110 촬영 묶음 | 이미지 | 그중 배경 이미지 |
|---|---:|---:|---:|---:|
| train | 23곳 | 162개 | 70,169장 | 6,387장 |
| val | 6곳 | 35개 | 15,055장 | 1,387장 |
| test | 8곳 | 35개 | 15,055장 | 1,384장 |

- 혼합 데이터셋은 101의 장소를 다시 배정했다.
- 110은 분 단위로 [촬영 묶음](GLOSSARY.md#데이터-분할)을 나눴다. 같은 시각의 A·B 카메라는 한 분할에 속한다.
- 110은 배경 이미지가 부족해 목표 비율 10%에 미달했다.
- 110에서 분할을 넘나드는 동일 이미지 27쌍을 확인했다.
  [데이터 품질 검증](records/experiments/baseline-evaluation-report.md#2-데이터-품질-검증과-메타데이터)
- 자세한 구성: [dataset-split-plan 6절](plans/phase_0/data/dataset-split-plan.md#6-ai-hub-110-사용-계획)

### 4.3 저장 방식

원본과 가공본의 저장 관계는 아래와 같다. v2의 표본 수는 [분할 표](#42-분할)를 참조한다.

| 데이터셋 | 출처 | 이미지 수 | 이미지 저장 위치 | 주 용도 |
|---|---|---:|---|---|
| `aihub101-person-s3-location-v1` | AI Hub 101 | 86,181장 | HDD (`data/raw/` 링크) | 이전 `person` 3분할 |
| `detect-person-all` | AI Hub 101 + 110 | 100,279장 | HDD 원본 + SSD 110 프레임 (`images/` 링크) | 101·110 혼합 원본 해상도 |
| `detect-person-all-640` | `detect-person-all` 해상도 축소 | 100,279장 | SSD (`images/` 640×360 복사본) | 기존 학습 5건의 입력 ([ADR-0008](specs/adr/adr-0008-resized-ssd-training-copy.md)) |
| `aihub110-person-100k-long640-s3-v1` | 110 전용 | 100,000장 | SSD (긴 변 상한 640) | 110 전용 v2의 이미지 원본 |

- [두 640 v2 가공본](specs/data/dvc-tracking.md#2분할-v2)은 각각 원본 640 데이터셋의 `images/`를 공유한다.
- 라벨은 COCO JSON이다. 이유: [ADR-0001](specs/adr/adr-0001-coco-json-labels.md)
- COCO의 `file_name`은 각 데이터셋의 이미지 루트 기준 상대 경로다.
  101 단독 데이터셋은 `data/raw/`를 기준으로 한다.
- [릴리스 목록](../../data/registry/datasets.yaml)에서 UID와 경로를 찾는다.
  기존 이름과 실제 위치의 대응은 [ADR-0013](specs/adr/adr-0013-dataset-release-identity.md)을 따른다.
- 축소본은 SSD에서 읽는다. 저장 긴 변의 상한은 `long640`처럼 표기한다. ([ADR-0008](specs/adr/adr-0008-resized-ssd-training-copy.md))
- 실사용 데이터는 `data/processed/raw/<이름>/`, 작동 확인용 표본은 `data/processed/smoke/<이름>/`에 쓴다.
- LibreYOLO용 YAML은 `configs/data/<이름>.yaml`에 쓴다.
- 분할 안(`*.splits.yaml`)은 git에 올린다.
- 혼합 데이터셋은 `images/` 아래의 링크를 따라 읽는다. 해상도 축소본은 같은 구조의 복사본을 읽는다.
- MP4만 있는 110 영상의 영상별 38장 추출본은 `data/processed/raw/aihub110-frames-v1/`에 있다. ([ADR-0007](specs/adr/adr-0007-video-frames-image-root.md), 제안)
- DVC는 가공 데이터셋과 YAML, `weights/`의 외부 원본 4개와 첫 50에폭 최고점 5개, 종료본 5개와 [연장 후 최고점 3개](specs/data/dvc-tracking.md#12-100에폭-최고점-복원)를 추적한다. DVC 원격 저장소는 아직 없다. ([dvc-tracking](specs/data/dvc-tracking.md))

## 5. 학습

### 5.1 실행

| 실행 목적 | 설정 | 데이터, 에폭 | 로컬 결과 루트 | 기본 추적 |
|---|---|---|---|---|
| 스모크 학습 | `experiment=smoke` | 직접 생성한 표본, 1에폭 | `outputs/workspace/detect/` | `none`. 서버가 필요 없다 |
| 기준선 학습 | `experiment=baseline` | `aihub101-person-s2-location-v1`, 기본 100에폭 | `outputs/workspace/detect/` | `mlflow` |
| [P2 기준 가중치 생성](../../configs/train/experiment/p2_baseline.yaml) | `experiment=p2_baseline` | `detect-person-all-640-2split`, 0에폭 | `outputs/workspace/detect/` | `none` |

작동 확인용 표본은 2026-12-24에 정리했다.
[101 표본 생성](../../README.md#원본에서-새로-만들기) 후 초기 가중치를 준비한다.
[스모크 학습](../../README.md#한-에폭으로-동작-확인)에서 실제 생성한 이름을 `data`에 지정한다.

종료 로그의 저장 경로에서 `run.json`과 `progress.json`을 확인한다.
기준선 학습은 [학습 명령](../../README.md#학습)을 따른다.
기존 3분할 학습을 재현할 때만 해당 데이터셋을 지정한다.
예를 들어 혼합 축소본은 `data=detect-person-all-640`이다.

- `p2_baseline`은 가중치를 옮긴 직후의 상태를 저장한다. 50에폭 학습과 구분한다.
- 스모크 학습은 `purpose=smoke`로 구분한다.
- 스모크는 로컬에서 `tracking=none`으로 실행한다. `tracking=mlflow`를 지정하면 실행이 중단된다. [스모크 설정](../../configs/train/experiment/smoke.yaml)
- 과거에 로컬에만 기록한 실행은 MLflow에 자동 등록되지 않는다.
- MLflow 추적 시 시스템 지표도 수집한다. 에폭별 학습 지표와 별개다.
  `tracking.log_system_metrics=false`로 끈다. [mlflow-tracking-spec 5.1절](specs/tracking/mlflow-tracking-spec.md#51-params와-metrics)
- 조회 순서: [실제 실행 기록 확인](plans/phase_1/tracking/training-naming-plan.md#실제-실행-기록-확인)

학습을 재개할 때는 아래 예시에 중단된 실행의 폴더명을 넣는다.

```bash
docker compose run --rm lab python scripts/train/run_training.py \
  resume="outputs/workspace/detect/<timestamp>"
```

중단된 학습은 실행 폴더의 설정과 `weights/last.pt`로 재개한다.
학습을 연장할 때는 `train.epochs`와 `train.patience`만 바꿀 수 있다.
완료한 학습의 종료본은 연장 전에 해당 실행의 `weights/`에 보존한다.
[재개 설정 이력](specs/training/training-logging-design.md#재개-설정-이력)

| 설정 그룹 | 값 | 위치 |
|---|---|---|
| `model` | `yolox-s`(기본), `yolox-m`, `yolo9-t`, `yolo9-s`, `yolo9_p2-s`, `dfine-s`, `rfdetr-s` | `configs/train/model/` |
| `tracking` | `mlflow`(기본), `none`(스모크는 이 값만 허용) | `configs/train/tracking/` |
| `experiment` | `smoke`, `baseline`, `p2_baseline` | `configs/train/experiment/` |

- `cache`는 항상 `false`다. 원본이 읽기 전용이다.
- 모델 후보와 설치 조건: [libreyolo-models](records/libreyolo/libreyolo-models.md)

### 5.2 결과와 기록

[outputs·MLflow·FiftyOne 연결 방식](specs/tracking/experiment-classification-log-design.md#7-outputs와-mlflow-fiftyone에서-실행-찾기)에서 같은 실행을 찾는다.
[RF-DETR-S 50·100에폭 예시](specs/tracking/experiment-classification-log-design.md#rf-detr-s-50에폭과-100에폭-비교)에서 학습 1건과 평가 2건, 비교 1건을 연다.
[재평가 전 저장 현황](records/experiments/baseline-evaluation-report.md#재평가-전-저장-현황)은 2026-12-21에 확인한 기록이다.

```mermaid
flowchart LR
    T[학습] -->|가중치| E[평가]
    T -->|가중치| I[단독 추론]
    I -.예측 재사용.-> E
    E -->|평가 A와 B| C[비교]
    T & I & E & C --> W["실행별 작업 폴더<br/>workspace/detect/"]
    W -->|파일 게시| M[(MLflow)]
    M -->|연결 조건을 통과한 val 평가와 비교| F[FiftyOne]
    W --> R["실행별 위치<br/>reports/index.md"]
    M -->|Run 링크| R
```

기본 환경에서 게시한 파일의 [기준 원본](specs/tracking/ssot-spec.md)은 MLflow에 있다.
검증을 마친 파일은 작업 폴더에서 상대 링크로 연다.
가중치와 미게시 파일은 작업 폴더에 남는다.

> [!note] 갱신됨 · val 검수
> 기본 평가 대상은 혼합 v2다. 두 평가를 비교하려면 [비교 작업](../../README.md#두-평가-실행-비교)을 따로 실행한다.
> [val 모드](../../docker/compose.fiftyone-val.yaml)에서는 `eval_mix-f1`과 `eval_110-f1`을 사용한다.
> 새 데이터셋은 첫 적격 실행을 가져올 때 등록한다.
> 과거 실행은 [MLflow에서 각각 선택](specs/tracking/mlflow-tracking-spec.md#fiftyone-연결-상태)한다.
> `linked`가 되면 Run 설명에서 [저장 뷰](specs/evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)를 연다.
> 기존 110 학습 라벨과 [보정본](../../README.md#보정된-v3-확인)은 전체 가공본 모드에서 확인한다.

| 기록 | 위치 | 내용 |
|---|---|---|
| 학습·스모크 | `outputs/workspace/detect/<timestamp>/` | 학습 로그, 검증 지표, `weights/`와 `artifacts/figures/` |
| 단독 추론 | `outputs/workspace/detect/<timestamp>/` | `predictions.json`과 추론 출처 |
| 평가 | `outputs/workspace/detect/<timestamp>/` | 예측, 판정, 지표와 사례 표 |
| 비교 | `outputs/workspace/detect/<timestamp>/` | 두 평가의 출처, `metrics.json`과 `comparison.csv` |
| 학습 데이터 검수 | `outputs/fiftyone/audit/train/<데이터셋>/` | FiftyOne 검수표 |
| 데이터 검증 | `outputs/fiftyone/audit/val/<데이터셋>/` | 데이터 품질과 분할 간 누출 검사 |
| 학습·평가·추론 스윕 | `outputs/workspace/sweeps/detect/<스윕 ID>/` | `multirun.yaml` |
| [MLflow](http://127.0.0.1:5000) | `outputs/mlflow/` | 학습·추론·평가·비교의 설정, 지표, 태그와 게시한 파일 |
| [실행별 위치](../../outputs/reports/index.md#실행별-위치) | `outputs/reports/` | 작업 폴더와 MLflow 링크, FiftyOne 검색어, [연관 실행](../../outputs/reports/lineage.md) |
| [FiftyOne](http://127.0.0.1:5151) val·수동 검수 | Docker 볼륨 `fiftyone-manual-state` | 검증본, 검수 태그와 저장 뷰 |
| [val 동기화](specs/tracking/ssot-spec.md#5-별도-보존이-필요한-기록) | `outputs/fiftyone/val/` | 과거 실행 기준 `history.json`과 재생성 가능한 색인 `validation.json` |
| [전체 가공본 검수](../../README.md#전체-가공본-자동-검수) | Docker 볼륨 `fiftyone-state` | 기존 110 학습 라벨 등 별도 검수 이력 |
| 모델 내보내기 | `outputs/models/` | `dry_run=false`로 검증을 통과한 추론용 가중치 |

- MLflow는 작업과 데이터셋으로 실행을 묶는다. 혼합 학습 5건은 `train_mix-legacy`에 있다.
- 해당 5건은 학습을 마쳤지만 과거 분할 간 이미지가 겹친다. [실행 완료와 입력 검증](specs/tracking/ssot-spec.md#3-값이-다를-때의-판단-순서)을 구분한다.
- Run Name은 실행 폴더명으로 시작한다. 한국 시각을 마이크로초까지 기록한다.
- 실행 ID와 상태는 `run.json`에서 확인한다. 로그는 `log.txt`에 합친다. 학습과 검증 이력은 `progress.json`에서 확인한다.
- 재개 지표는 기존 MLflow Run에 이어 쓴다.
- [색인](specs/tracking/ssot-spec.md#1-같은-실행인지-확인한다)의 `experiment_name`과 `mlflow_run_name`으로 조회한다. `recorded_experiment_name`은 실행 당시 이름이다.
- 태그에는 Git 커밋, 데이터셋과 출처, 데이터·분할 해시, 모델과 목적을 남긴다.
- `outputs/workspace/detect/experiments.csv`는 자동 색인이다. `EXPERIMENTS.md`는 수동 기록이다.
- `outputs/`, `data/processed/`의 실행 자료와 로컬 서비스 링크는 해당 환경에서만 열린다.
- 기록 규격: [mlflow-tracking-spec](specs/tracking/mlflow-tracking-spec.md)
- 학습 실행 기록: [training-logging-design](specs/training/training-logging-design.md)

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

| 알고 싶은 내용 | 먼저 읽을 문서 | 이어서 볼 문서 |
|---|---|---|
| 어떤 이미지와 라벨을 쓰는가? | [101 시내도로](records/datasets/aihub-101-cctv.md) · [110 보호구역](records/datasets/aihub-110-child-zone.md) | [분할과 데이터셋 생성](plans/phase_0/data/dataset-split-plan.md) |
| 학습은 어떻게 실행하고 재개하는가? | [학습 구조](specs/training/training-architecture.md) | [실행 폴더와 재개](specs/training/training-logging-design.md) · [MLflow 기록](specs/tracking/mlflow-tracking-spec.md) |
| 평가 조건과 남은 작업은 무엇인가? | [Phase 2 작업 순서](plans/phase_2/roadmap/phase2-plan.md#3-실행-순서) | [비교 조건](specs/evaluation/evaluation-protocol.md) |
| 어떤 성능을 측정했는가? | [학습 중 검증](records/experiments/baseline-comparison-e50.md) | [혼합·110 전용 v2 평가](records/experiments/detection-v2-results.md) · [과거 3분할 평가](records/experiments/baseline-evaluation-report.md) |
| 모델이 놓친 보행자를 어떻게 찾는가? | [정량 평가](specs/evaluation/quantitative-evaluation.md) · [정성 평가](specs/evaluation/qualitative-evaluation.md) | [실패 사례와 후속 실험](plans/phase_2/evaluation/error-analysis-strategy.md) |

전체 목록은 [index](index.md)에 있다.
