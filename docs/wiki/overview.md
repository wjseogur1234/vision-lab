---
type: overview
version: "0.6.0-draft.19"
tags: [overview]
sources: ["wiki/phase_0/analyses/dataset-split-plan.md", "wiki/phase_1/analyses/training-architecture.md", "wiki/requirements/mlflow-tracking-spec.md", "adr/adr-0004-short-run-dataset-names.md", "adr/adr-0006-mlflow-experiment-names.md", "adr/adr-0007-video-frames-image-root.md", "adr/adr-0008-resized-ssd-training-copy.md", "wiki/phase_2/analyses/phase2-plan.md", "wiki/phase_2/analyses/baseline-evaluation-report.md", "adr/adr-0009-experiment-classification-and-log-separation.md", "adr/adr-0011-detect-output-hierarchy-and-run-naming.md"]
created: 2026-11-16
updated: 2026-12-12
---

# Overview — vision-lab

> [!note] 진행 상태는 2026-12-12 기준이다.

이 페이지는 프로젝트 전체를 한 번에 설명한다.
자세한 내용은 각 절의 링크를 따라 읽는다.

## 1. 한눈에 보기

| 항목 | 내용 |
|---|---|
| 목표 | LibreYOLO로 vision AI 모델을 학습한다 |
| 첫 과제 | CCTV 영상에서 보행자를 검출한다 |
| 주 데이터 | AI Hub 101 CCTV 데이터의 Bbox |
| 클래스 | `person` 1개 |
| 라벨 형식 | COCO JSON. 원본은 복사하지 않는다. 학습용 축소 복사본만 SSD에 둔다 |
| 분할 기준 | 장소 단위. train 70%, val 15%, test 15% |
| 기준 모델 | 미정. 후보 `yolo9_p2-s`, `dfine-s` ([baseline-spec](requirements/baseline-spec.md)). 기본 학습 설정은 `yolox-s` |
| 실험 기록 | MLflow 서버 (`compose.yaml`의 `mlflow`) |
| 데이터 버전 | DVC로 가공 데이터와 가중치를 추적한다 |
| 실행 환경 | Docker `lab` 서비스 |

## 2. 진행 단계

| 단계 | 다루는 것 | 상태 |
|---|---|---|
| 준비 | 프로젝트 구성, Docker 환경 | 완료 |
| Phase 0 | 데이터셋 구조, 전처리, 불러오기 | 거의 완료. 분할 안 최종 검토가 남았다 |
| Phase 1 | 학습, 실험 관리 | 진행 중. 기준선 50 epoch 5개 모델 학습을 마쳤다. 기준선 정의 초안을 썼다. 확정이 남았다 |
| Phase 2 | 추론, test 평가, checkpoint 비교, API 설계 | 5개 모델의 기준 가중치와 학습 가중치를 val·test에서 비교했다. 추론 API는 설계 단계다. [평가 보고서](phase_2/analyses/baseline-evaluation-report.md) · [API 설계](phase_2/analyses/inference-api-spec.md) |
| Phase 3 | vision task 확장 (Tracking, Segmentation) | 시작 전 |

지금까지 확인한 것은 다음과 같다.

- 전체 `aihub101-ped-v2` 데이터셋을 만들었다.
- `person-v3`의 분할별 집계가 v2와 일치했다. 기준 데이터와 학습용 YAML을 DVC에 등록했다. [2차 구현과 검증](phase_1/analyses/training-naming-plan.md)
- `yolox-s`로 1 epoch 학습을 확인했다(`smoke-v2`, 약 22분).
- `scripts/training/train.py`로 mini 1 epoch 학습을 마쳤다(`yolox-s_aihub101-ped-mini`, 2026-11-29).
- 101·110 혼합 `detect-person-all`(100,279장)을 만들었다. mini로 1 epoch 스모크를 마쳤다(2026-12-07).
- 학습용 SSD 640 축소 복사본 `detect-person-all-640`(100,279장)을 만들고 DVC에 등록했다(2026-12-07). [ADR-0008](../adr/adr-0008-resized-ssd-training-copy.md)
- `yolo9_p2-s`가 `yolo9-s` 가중치를 옮겨 받아 1 epoch 스모크를 마쳤다(2026-12-08). [libreyolo-models](phase_1/analyses/libreyolo-models.md#yolo9_p2-s-가중치-옮겨-받기)
- `rfdetr-s` 학습 설정과 의존성(`rfdetr-train`, `torch-hungarian`, C 컴파일러)을 추가했다(2026-12-09~10).
- 기준선 50 epoch 학습 5개를 마쳤다(2026-12-08~10). `yolo9_p2-s`가 val mAP50-95 0.3450으로 가장 높다. [baseline-comparison-e50](phase_1/analyses/baseline-comparison-e50.md)
- 5개 모두 epoch 30~40에서 최고점이고 epoch 50에서 떨어졌다. 원인은 확인하지 않았다. [5.2절](phase_1/analyses/baseline-comparison-e50.md#52-epoch-50에서-모두-떨어졌다)
- `experiment=baseline`의 기본값 100 epoch로는 아직 학습하지 않았다.
- Phase 2 계획과 결정 7건(Run 이름, MLflow tag, 모델 역할, 사전 학습 모델 범위, val·test 정책, 고정 기준값, 메타데이터 범위)을 사용자가 승인했다(2026-12-11). [phase2-plan 2절](phase_2/analyses/phase2-plan.md#2-확정한-결정-2026-12-11-사용자-승인)
- Phase 2는 새 학습 없이 기준 가중치 5개와 fine-tuned 가중치 5개를 같은 조건으로 평가한다. test는 최종 비교에 1회만 쓴다. [evaluation-protocol](phase_2/concepts/evaluation-protocol.md)

## 3. 전체 흐름

원본에서 학습 결과까지 일곱 단계를 거친다. 4번과 6번은 필요할 때만 실행한다.
각 단계는 별도 스크립트로 실행한다. 이유: [ADR-0002](../adr/adr-0002-scripts-by-output-stage.md)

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
    EX --> FR[data/processed/<br/>aihub110-frames/]
    SY --> BC[build_coco]
    MI --> BC
    FR --> BC
    BC --> PD[data/processed/&lt;이름&gt;/<br/>configs/data/&lt;이름&gt;.yaml]
    PD --> RS[resize_dataset<br/>선택]
    RS --> PR[data/processed/&lt;이름&gt;-640/<br/>SSD 축소 복사본]
    PD --> TR[train]
    PR --> TR
    DR --> TR
    TR --> OUT[outputs/runs/detect/train/&lt;실행명&gt;/]
    TR --> MF[(MLflow)]
```

| 순서 | 명령 | 만드는 것 | 자세한 문서 |
|---|---|---|---|
| 1 | 원본 연결 (README) | `data/raw/<데이터셋>` 심볼릭 링크 | [aihub-101-cctv](phase_0/entities/aihub-101-cctv.md) |
| 2 | `scripts/data/build_raw_manifest.py` | 원본과 라벨의 대응표 | [raw-manifest](phase_0/analyses/raw-manifest.md) |
| 3 | `scripts/data/propose_splits.py` | 장소별 분할 안 | [dataset-split-plan 4절](phase_0/analyses/dataset-split-plan.md#4-분할-절차) |
| 4 | `scripts/data/extract_child_frames.py` | 110 MP4에서 뽑은 JPG. MP4만 있는 영상에 쓴다 | [ADR-0007](../adr/adr-0007-video-frames-image-root.md) |
| 5 | `scripts/data/build_coco.py` | COCO JSON과 데이터셋 YAML | [dataset-split-plan 5절](phase_0/analyses/dataset-split-plan.md#5-데이터셋-만들기) |
| 6 | `scripts/data/resize_dataset.py` | 긴 변 640 축소 복사본과 데이터셋 YAML. SSD에 둔다 | [ADR-0008](../adr/adr-0008-resized-ssd-training-copy.md) |
| 7 | `scripts/train/run_training.py` | 실행 기록, 가중치, 지표, MLflow Run | [training-architecture](phase_1/analyses/training-architecture.md) |

Hydra 스크립트(2, 3, 5, 7번)는 `docker compose run --rm lab python <스크립트> [키=값 ...]` 형식으로 실행한다.
4번과 6번은 `--옵션 값` 형식으로 실행한다. 예: `--source detect-person-all --name detect-person-all-640`.
이미지를 읽는 경로: [training-architecture 8절](phase_1/analyses/training-architecture.md#8-데이터-흐름)

## 4. 데이터

### 4.1 원본 데이터셋

| 데이터셋 | 내용 | 쓰임 |
|---|---|---|
| [aihub-101-cctv](phase_0/entities/aihub-101-cctv.md) | 시내도로 CCTV. Bbox, Tracking, Segmantation | Bbox는 학습에 쓴다. 나머지는 Phase 3 후보 |
| [aihub-110-child-zone](phase_0/entities/aihub-110-child-zone.md) | 어린이 보호구역 CCTV. 4K 프레임, VOC XML, MP4 | `detect-person-all`에 넣었다. 영상 371개, 영상마다 38장 |
| [aihub-095-accident](phase_0/entities/aihub-095-accident.md) | 교통사고 영상. 상자 라벨 없음 | 학습에 쓰지 않는다. Phase 2 확인 영상 후보 |

- 원본은 `RAW_DATA_DIR`에 있다. 컨테이너에 읽기 전용으로 연결된다.
- `data/raw/` 아래 항목은 심볼릭 링크다. 직접 마운트하면 학습 시작이 느리다.
- 101 Bbox 라벨에는 이미지 163,913장이 있다(라벨 기준).
- 그중 JPG 163,901장이 라벨과 1대1로 연결됐다(파일 기준).

### 4.2 분할

AI Hub의 공식 Validation 카메라는 모두 Training에도 있다.
같은 카메라는 배경이 같다. 그래서 검증 점수가 부풀려진다.
이 프로젝트는 장소 단위로 다시 나눈다.
같은 장소의 이미지는 한 분할에만 들어간다.

`v2` 분할의 집계는 `data/processed/aihub101-ped/metadata.yaml`에서 확인한다.

| 분할 | 장소 | 이미지 | 그중 배경 이미지 |
|---|---:|---:|---:|
| train | 25곳 | 60,326장 | 6,033장 |
| val | 6곳 | 12,928장 | 1,293장 |
| test | 6곳 | 12,927장 | 1,293장 |

- 배경 이미지는 보행자가 없는 이미지다. 분할마다 10%를 넣는다.
- test는 Phase 2의 최종 평가에만 쓴다.
- 자세한 배정 표: [dataset-split-plan 4.1절](phase_0/analyses/dataset-split-plan.md#41-배정-안-v2-검토-전)

`detect-person-all`은 101과 110을 합친 데이터셋이다. 전체 100,279장이다.

| 분할 | 101 장소 | 110 촬영 묶음 | 이미지 | 그중 배경 이미지 |
|---|---:|---:|---:|---:|
| train | 23곳 | 162개 | 70,169장 | 6,387장 |
| val | 6곳 | 35개 | 15,055장 | 1,387장 |
| test | 8곳 | 35개 | 15,055장 | 1,384장 |

- 110은 촬영 시각(분 단위)으로 묶어 나눈다. 같은 시각의 A/B 카메라는 같은 분할이다.
- 110의 배경 이미지는 10%보다 적다.
- 자세한 구성: [dataset-split-plan 6절](phase_0/analyses/dataset-split-plan.md#6-ai-hub-110-사용-계획)

### 4.3 저장 방식

현재 쓰는 주요 가공 데이터셋은 다음과 같다.

| 데이터셋 | 출처 | 이미지 수 | 이미지 저장 위치 | 주 용도 |
|---|---|---:|---|---|
| `person` | AI Hub 101 | 86,181장 | HDD (`data/raw/` 링크) | 101 단일 기준 데이터셋 |
| `detect-person-all` | AI Hub 101 + 110 | 100,279장 | HDD 원본 + SSD 110 프레임 (`images/` 링크) | 101·110 혼합 원본 해상도 |
| `detect-person-all-640` | `detect-person-all` 축소 | 100,279장 | SSD (`images/` 640×360 복사본) | 빠른 본격 학습용 ([ADR-0008](../adr/adr-0008-resized-ssd-training-copy.md)) |
| `person-mini`, `detect-person-all-mini` | 각 전체의 약 6.5% | 약 5,600~6,500장 | 원본 링크와 같음 | 빠른 동작 확인(smoke) |

- 라벨은 COCO JSON이다. 이유: [ADR-0001](../adr/adr-0001-coco-json-labels.md)
- COCO의 `file_name`은 `data/raw/` 기준 원본 경로다. 이미지는 복사하지 않는다.
- 학습용 축소 복사본은 `data/processed/<이름>-640/`에 둔다. SSD에서 읽는다. ([ADR-0008](../adr/adr-0008-resized-ssd-training-copy.md))
- 가공 결과는 `data/processed/<이름>/`에 쓴다.
- LibreYOLO용 YAML은 `configs/data/<이름>.yaml`에 쓴다.
- 분할 안(`*.splits.yaml`)은 git에 올린다.
- 합친 데이터셋은 `data/processed/<이름>/images/`의 링크를 이미지 루트로 쓴다.
- MP4만 있는 110 영상은 필요한 프레임만 `data/processed/aihub110-frames/`에 추출한다. ([ADR-0007](../adr/adr-0007-video-frames-image-root.md), 제안)
- 가공 데이터, 데이터셋 YAML, 초기 가중치는 DVC로 추적한다. DVC 원격 저장소는 아직 없다. ([dvc-tracking](phase_0/entities/dvc-tracking.md))

## 5. 학습

### 5.1 실행

| 실행 목적 | 설정 | 데이터, 에폭 | 로컬 결과 루트 | 기본 추적 |
|---|---|---|---|---|
| 동작 확인(스모크) | `experiment=smoke` | `person-mini`, 1에폭 | `outputs/runs/detect/smoke/` | `none`. 서버가 필요 없다 |
| 기준선 | `experiment=baseline` | `person`, 기본 100에폭 | `outputs/runs/detect/train/` | `mlflow` |

```bash
docker compose run --rm lab python scripts/train/run_training.py experiment=smoke                             # 서버 없이 실행
docker compose up -d mlflow                                                                             # MLflow 서버
docker compose run --rm lab python scripts/train/run_training.py experiment=baseline                          # person 기준선
docker compose run --rm lab python scripts/train/run_training.py experiment=baseline data=detect-person-all-640  # SSD 축소본 학습
```

- 두 결과 루트는 실행 번호를 따로 매긴다. 둘 다 `run-001`부터 시작한다.
- 스모크는 로컬에서 `tracking=none`으로 실행한다. `tracking=mlflow`를 지정하면 실행이 중단된다. [스모크 설정](../../configs/train/experiment/smoke.yaml)
- 과거에 로컬에만 기록한 실행은 MLflow에 자동 등록되지 않는다.
- MLflow 추적 시 시스템 지표도 수집한다. 에폭별 학습 지표와 별개다.
  `tracking.log_system_metrics=false`로 끈다. [mlflow-tracking-spec 5.1절](requirements/mlflow-tracking-spec.md#51-params와-metrics)
- 조회 순서: [실제 실행 기록 확인](phase_1/analyses/training-naming-plan.md#실제-실행-기록-확인)

학습을 재개할 때는 아래 예시에 중단된 실행의 폴더명을 넣는다.

```bash
docker compose run --rm lab python scripts/train/run_training.py \
  resume="outputs/runs/detect/train/<중단된 실행의 폴더명>"
```

재개는 저장한 설정과 `weights/last.pt`를 쓴다.
재개 명령에는 다른 설정값을 추가할 수 없다.
[재개 설정 이력](phase_1/analyses/training-logging-design.md#재개-설정-이력)

| 설정 그룹 | 값 | 위치 |
|---|---|---|
| `model` | `yolox-s`(기본), `yolox-m`, `yolo9-t`, `yolo9-s`, `yolo9_p2-s`, `dfine-s`, `rfdetr-s` | `configs/train/model/` |
| `tracking` | `mlflow`(기본), `none`(스모크 기본) | `configs/train/tracking/` |
| `experiment` | `smoke`, `baseline`, `p2_baseline` | `configs/train/experiment/` |

- `cache`는 항상 `false`다. 원본이 읽기 전용이다.
- 모델 후보와 설치 조건: [libreyolo-models](phase_1/analyses/libreyolo-models.md)

### 5.2 결과와 기록

| 기록 | 위치 | 내용 |
|---|---|---|
| 학습 폴더 | `outputs/runs/detect/train/<실행명>/` | 상태와 출처, 최초 설정, 로그, 지표, 체크포인트 |
| 스모크 폴더 | `outputs/runs/detect/smoke/<실행명>/` | 1에폭 동작 확인용 실행 기록과 체크포인트 |
| 스윕 폴더 | `outputs/runs/detect/sweeps/<스윕 ID>/` | `multirun.yaml`. 작업별 결과는 각 학습 폴더에 저장 |
| MLflow | `outputs/mlflow/` | params, epoch별 metrics, 시스템 지표, 출처 tag, 설정과 가중치 파일 |

- 기본 학습 실행명에는 번호, 모델, 변경 내용, 데이터셋이 들어간다.
  스모크 실행명은 `run-<번호>__<모델>__smoke`다.
- 실행 ID와 상태는 `run.json`에서 확인한다.
- 검사와 예외는 `execution.log`에 남는다.
  학습 진행은 `train.log`에 남는다.
- 재개 지표는 기존 MLflow Run에 이어 쓴다.
- MLflow에서 학습 Run은 `person-detection/train`, 평가 Run은 `person-detection/eval`에서 조회한다.
- tag에 git 커밋, 데이터셋, 원본 폴더 이름, 데이터 해시, 분할 해시, 모델, 목적을 남긴다.
- 로컬 실행 폴더와 MLflow Run은 같은 이름을 쓴다. [ADR-0011](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md)
- 기록 규격: [mlflow-tracking-spec](requirements/mlflow-tracking-spec.md)
- 학습 실행 기록: [training-logging-design](phase_1/analyses/training-logging-design.md)

### 5.3 확인한 성능

| 실행 | 데이터 | epoch | val mAP50 | val mAP50-95 | 시간 |
|---|---|---:|---:|---:|---|
| `smoke-mini` | mini | 1 | 0.445 | 0.212 | 약 72초 |
| `yolox-s_aihub101-ped-mini` | mini | 1 | 0.429 | 0.183 | 약 107초 |
| `smoke-v2` | `v2` 전체 | 1 | 0.351 | 0.176 | 약 22분 |

- 세 값은 동작 확인용이다. 성능 비교에 쓰지 않는다.
- `smoke-mini`는 MLflow 연동 전 실행이다. 결과 폴더는 지금 없다.
- `yolox-s_aihub101-ped-mini`는 `scripts/training/train.py`로 실행했다. MLflow에도 기록돼 있다.
- 작은 보행자의 mAP가 낮다(mAP_small 약 0.03).
- 지표의 뜻: [libreyolo-metrics](phase_1/concepts/libreyolo-metrics.md). `precision`과 `recall`은 실제 정밀도·재현율이 아니다.
- HDD 원본에서 읽으면 100 epoch에 약 37시간이 걸린다. 그래서 SSD 축소 복사본으로 학습한다. ([ADR-0008](../adr/adr-0008-resized-ssd-training-copy.md))
- 출처: [dataset-split-plan 8절](phase_0/analyses/dataset-split-plan.md#8-mini-검증-결과-2026-11-24)

## 6. 주요 결정

| 결정 | 근거 문서 |
|---|---|
| 장소 단위 분할 | [dataset-split-plan 3절](phase_0/analyses/dataset-split-plan.md#3-분할-방법-비교) |
| 클래스 `person` 1개 | [dataset-split-plan 5.2절](phase_0/analyses/dataset-split-plan.md#52-거르는-기준) |
| 라벨은 COCO JSON, 이미지 복사 없음 | [ADR-0001](../adr/adr-0001-coco-json-labels.md) |
| 110은 촬영 묶음 단위 분할, 영상마다 38장 | [dataset-split-plan 6.1절](phase_0/analyses/dataset-split-plan.md#61-촬영-묶음-단위-분할) |
| 110 MP4 프레임 추출, 합친 데이터셋의 이미지 루트 링크 (제안) | [ADR-0007](../adr/adr-0007-video-frames-image-root.md) |
| 학습용 이미지는 긴 변 640 축소 복사본을 SSD에 둔다 | [ADR-0008](../adr/adr-0008-resized-ssd-training-copy.md) |
| 장소 배정은 지역 탐색 유지. sklearn 분할은 쓰지 않음 | [dataset-split-plan 4.4절](phase_0/analyses/dataset-split-plan.md#44-배정-도구-비교-2026-12-07) |
| 전처리 스크립트는 산출물 단계별 | [ADR-0002](../adr/adr-0002-scripts-by-output-stage.md) |
| 작업별 결과 폴더와 `run-` 접두사 | [ADR-0011](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md) |
| 학습·평가 Experiment 분리와 로컬 스모크 | [ADR-0009](../adr/adr-0009-experiment-classification-and-log-separation.md) |
| 데이터셋은 같은 이름으로 다시 생성할 때 버전을 붙인다 | [ADR-0005](../adr/adr-0005-processed-dataset-names.md) |
| MLflow 서버 + SQLite, `forkserver` worker | [training-architecture 10절](phase_1/analyses/training-architecture.md#10-libreyolo-연동-지점) |
| git 수정 상태여도 학습 허용, tag로 기록 | [mlflow-tracking-spec 5.2절](requirements/mlflow-tracking-spec.md#52-필수-tags) |

## 7. 열린 질문

- 기준 모델, epoch, 합격 기준, Orin Nano 측정 조건을 정해야 한다. ([baseline-spec 7절](requirements/baseline-spec.md#7-정해야-할-것))
- `v2` 장소 배정 안을 고정해야 한다. ([dataset-split-plan 7절](phase_0/analyses/dataset-split-plan.md#7-정해야-할-것))
- 배경 비율(현재 10%)과 카메라별 프레임 상한을 정해야 한다.
- 101 기준 모델과 101·110 혼합 모델을 비교해야 한다. 110 변환은 끝났다(`detect-person-all`).
- 110 배경 이미지 부족을 어떻게 다룰지 정해야 한다.
- DVC로 복원한 뒤 `images/` 링크를 다시 만드는 방법을 정해야 한다. ([dvc-tracking 1.1절](phase_0/entities/dvc-tracking.md#11-폴더-링크-처리-2026-12-07-확인))
- DVC 원격 저장소를 정해야 한다.
- 101 라벨의 `guideline`이 무엇인지 확인해야 한다. ([aihub-101-cctv 3.3절](phase_0/entities/aihub-101-cctv.md#33-라벨-json-형식))

## 8. 용어

| 용어 | 뜻 |
|---|---|
| raw manifest | 원본 파일과 라벨의 대응표. `data/interim/`에 있다. 지워도 다시 만든다 |
| 분할 안 | 장소를 train, val, test에 배정한 목록. `configs/prep/splits/*.splits.yaml` |
| 배경 이미지 | 보행자가 없는 이미지. 오검출을 줄이려고 넣는다 |
| `mini` | 전체의 약 6.5%로 만든 작은 데이터셋. 빠른 동작 확인용이다 |
| smoke | 코드가 끝까지 도는지 보는 짧은 학습 |
| Experiment | MLflow에서 학습 또는 평가 Run을 묶는 단위 |
| run | 학습·평가 등 한 번의 실행 기록 |
| tag | run에 붙이는 출처 정보. 걸러 보기에 쓴다 |
| `person` | 기준 데이터셋 이름. 같은 이름으로 다시 만들면 `person-v2`부터 쓴다 |
| `detect-person-all` | 101과 110을 합친 데이터셋. 축소본은 `detect-person-all-mini` |
| `detect-person-all-640` | `detect-person-all` 이미지를 긴 변 640으로 줄여 SSD에 저장한 학습 복사본 |
| 촬영 묶음 | 110 영상을 촬영 시각(분 단위)으로 묶은 단위. 110 분할의 단위다 |
| K | 110 영상마다 뽑는 프레임 수(`frames_per_video`). 지금 38 |
| Bbox | 사람 위치를 나타내는 사각형 라벨 |
| `dataset_source` | 원본 폴더 이름을 담는 tag |

## 9. 읽는 순서

처음 읽는 사람은 다음 순서를 따른다.

1. 이 페이지
2. [aihub-101-cctv](phase_0/entities/aihub-101-cctv.md) — 데이터 구조
3. [dataset-split-plan](phase_0/analyses/dataset-split-plan.md) — 분할과 데이터셋 생성
4. [training-architecture](phase_1/analyses/training-architecture.md) — 학습 코드 구조
5. [mlflow-tracking-spec](requirements/mlflow-tracking-spec.md) — 기록 규격
6. [training-logging-design](phase_1/analyses/training-logging-design.md) — 실행 폴더, 로그, 재개 설계
7. [phase2-plan](phase_2/analyses/phase2-plan.md) — Phase 2 계획. 설계 문서 5건으로 이어진다

전체 목록은 [index](index.md)에 있다.
