---
type: record
version: "0.2.0"
tags: [libreyolo, object-detection]
phase: [1]
sources: ["wiki/records/libreyolo/libreyolo-model-reference.md", "wiki/records/experiments/baseline-comparison-e50.md", "wiki/GLOSSARY.md", "wiki/specs/evaluation/evaluation-protocol.md", "../configs/eval/models.yaml", "wiki/records/experiments/detection-v2-results.md"]
created: 2026-11-19
updated: 2026-12-24
---

# LibreYOLO 모델

CCTV 보행자 검출 모델을 새로 학습하려면 [설정 모델 7종](#phase-1-설정-모델)에서 ID를 고른다.
이미 학습한 모델을 평가하려면 [평가 모델 ID](../experiments/baseline-evaluation-report.md#평가에-사용할-체크포인트)를 쓴다.

| P2로 할 일 | 지정할 값 | 가중치 출처 |
|---|---|---|
| 새 학습 시작 | `model=yolo9_p2-s` | YOLO9-S에서 옮긴다. 새 P2 검출층은 학습해야 한다 |
| 기존 모델 평가 | `model_id=yolo9_p2-s.04c4875f.best` | [레지스트리](../../../../configs/eval/models.yaml)가 가리키는 첫 50에폭 최고점 |
| 중단한 학습 재개 | `resume=<실행 폴더>` | [해당 실행의 마지막 상태](../../specs/training/training-logging-design.md#재개-설정-이력) |

학습에는 [101 단독 또는 혼합 데이터셋](../../GLOSSARY.md#가공-데이터셋)을 쓴다.
50에폭 비교에는 혼합 데이터셋의 해상도 축소본을 썼다.

## 프로젝트 환경

- `train` 그룹은 `libreyolo[fast-eval,mlflow,rfdetr-train]==1.8.0`과 `torch-hungarian==0.1.0rc0`을 지정한다. [pyproject.toml](../../../../pyproject.toml)
- `fast-eval` 옵션으로 `faster-coco-eval`을 함께 설치한다. 검증 시 `pycocotools` 폴백 경고가 나오지 않는다.
- `rfdetr-train`은 RF-DETR 학습용이다. `torch-hungarian`이 Triton으로 GPU 코드를 컴파일하므로 이미지에 `gcc`와 `libc6-dev`를 함께 설치했다. [Dockerfile](../../../../docker/Dockerfile)
- 2026-11-24 확인 기준 PyPI 최신 버전은 1.8.0이다. [libreyolo-model-reference](libreyolo-model-reference.md)
- 의존성은 프로젝트의 `uv.lock`에 잠겨 있다.
- Docker의 `lab` 서비스에서 학습 환경을 실행한다.
- `lab`은 호스트와 같은 UID(기본 1000)의 `lab` 계정으로 실행한다. 결과 파일이 root 소유가 되지 않는다.
- 모델 설정은 `weights/`의 공식 배포 파일명을 쓴다.
- YOLOX-s(`yolox-s`)로 COCO JSON 학습 1 epoch를 확인했다(2026-11-24). 결과는 [분할 계획 8.2절](../../plans/phase_0/data/dataset-split-plan.md#82-학습-확인)에 있다.
- YOLOv9-P2-s(`yolo9_p2-s`)로 1 epoch 학습을 확인했다(2026-12-08 당시 경로 `outputs/smoke/run-007`). yolo9-s 가중치를 옮겨 받았다. [P2 가중치 옮겨 받기](#yolo9_p2-s-가중치-옮겨-받기)
- 실험 기록 도구 연동은 [libreyolo-mlflow](libreyolo-mlflow.md)에 있다.

> [!note] 갱신됨 (2026-12-20)
> 기존 사전학습 사본 4개는 외부 원본과 SHA-256이 같았다.
> [외부 원본](../../specs/data/dvc-tracking.md#1-추적-대상)은 `weights/Libre*.pt`에서 읽는다.
> 새 P2 학습은 전이 직후 가중치를 `weights/initial.pt`에 보존한다.
> 기존 P2 학습에서는 전이 직후 파일을 남기지 않았다.
> [학습 5건](../experiments/baseline-comparison-e50.md)은 100에폭까지 연장했다.
> 평가용 모델은 첫 50에폭 최고점으로 고정했다.

> [!note] 갱신됨 (2026-12-24)
> 학습 설정은 모델 7종이다.
> [기본 평가 레지스트리](../../../../configs/eval/models.yaml)는 가중치 9개를 가리킨다.
> [실제 v2 평가](../experiments/detection-v2-results.md#실행별-합계-재확인)에는 학습 구간이 다른 가중치 7개도 포함했다.

## Phase 1 설정 모델

[모델 설정 폴더](../../../../configs/train/model/)에 있는 파일명에서 `.yaml`을 뺀 값이 학습 모델 ID다.
다음 예시는 프로젝트 루트에서 P2 설정만 출력한다.

```bash
docker compose run --rm lab python scripts/train/run_training.py model=yolo9_p2-s --cfg job --resolve
```

출력에서 `model.id`와 `model.model_class`를 확인한다.
두 값은 각각 `yolo9_p2-s`와 `LibreYOLO9P2`다.
가중치 파일명이 YOLO9-S인 이유는 [가중치 옮겨 받기](#yolo9_p2-s-가중치-옮겨-받기)에 있다.

| 모델 ID | 계열 | 가중치 경로 | 가중치 준비 | 용도 |
|---|---|---|---|---|
| `yolox-s` | YOLOX | `weights/LibreYOLOXs.pt` | 자동 내려받기 (DVC 추적) | 기본 학습 모델 |
| `yolox-m` | YOLOX | `weights/LibreYOLOXm.pt` | 자동 내려받기 | YOLOX 계열 상위 크기 비교 |
| `yolo9-t` | YOLOv9 | `weights/LibreYOLO9t.pt` | 자동 내려받기 | 경량 후보(공식 기본 예제) |
| `yolo9-s` | YOLOv9 | `weights/LibreYOLO9s.pt` | 자동 내려받기 (DVC 추적) | `yolox-s` 동급 크기 비교 |
| `yolo9_p2-s` | YOLOv9-P2 | `weights/LibreYOLO9s.pt` | `yolo9-s`에서 옮겨 받기 | 작은 보행자(`mAP_small`) 개선 후보 |
| `dfine-s` | D-FINE | `weights/LibreDFINEs.pt` | 자동 내려받기 (DVC 추적) | Transformer 계열 비교 후보 |
| `rfdetr-s` | RF-DETR | `weights/LibreRFDETRs.pt` | 자동 내려받기 (DVC 추적) | Transformer 계열 비교 후보 |

- `yolox-m`, `yolo9-t`를 뺀 5개는 50 epoch 기준선 학습을 마쳤다. 결과: [baseline-comparison-e50](../experiments/baseline-comparison-e50.md)

### yolo9_p2-s 가중치 옮겨 받기

2026-12-08에 확인했다. LibreYOLO 1.8.0 기준이다.

- 당시 `LibreYOLO9P2s.pt` 자동 내려받기는 HTTP 401로 실패했다(`outputs/smoke/run-006`).
- 공개된 P2 가중치는 `LibreYOLO9P2s-visdrone.pt`뿐이다.
  - VisDrone2019-DET 연구용 미리보기다. 항공 영상 10 클래스를 학습했다.
  - 라이선스는 CC BY-NC-SA 3.0이다. 비상업 용도로만 쓸 수 있다. 이 프로젝트는 쓰지 않는다.
- LibreYOLO는 yolo9 가중치를 yolo9_p2 모델로 옮겨 받는다(`TRANSFER_COMPATIBLE_FAMILIES`).
  - P3, P4, P5 검출 층은 yolo9 값을 받는다. 층 번호를 1칸씩 민다.
  - 새 P2(stride 4) 검출 층은 처음부터 학습한다.
- 모델 설정에 `model_class`와 `size`를 적으면 옮겨 받기로 학습한다.
  - 학습 코드는 빈 모델(`LibreYOLO9P2(None, size="s")`)을 만든다.
  - `weights`의 파일을 `train(pretrained=...)`로 넘긴다.
  - 재개는 실행 폴더의 `weights/last.pt`에서 모델을 읽는다. 옮겨 받기를 다시 하지 않는다.

```yaml
# configs/train/model/yolo9_p2-s.yaml
id: yolo9_p2-s
weights: weights/LibreYOLO9s.pt
model_class: LibreYOLO9P2
size: s
```

위 설정의 `LibreYOLO9s.pt`는 가중치를 옮길 때 쓰는 원본이다.
별도로 재현한 [0에폭 실행](../experiments/baseline-evaluation-report.md#부록-p2-초기화-확인)은 2026-12-20에 삭제했다.
[학습한 YOLO9-S와 P2를 비교한다](../experiments/baseline-evaluation-report.md#7-yolo9-s와-yolo9-p2-s-비교).
[평가 대상과 가중치 경로](../../specs/evaluation/evaluation-protocol.md#3-평가-대상)

아래는 `detect-person-all-mini`로 1에폭 스모크 학습을 한 결과다.

| 항목 | 값 |
|---|---|
| 옮겨 받은 텐서 | 1,332개 |
| 건너뛴 텐서 | 6개 (클래스 수가 다른 출력 층) |
| val mAP50 | 0.1668 |
| val mAP50-95 | 0.0723 |
| `last.pt` 다시 읽기 | `LibreYOLO9P2`, size `s`, 클래스 1개 |

## 보행자 검출 후보

공식 문서의 1.8.0 지원 범위를 기준으로 정리했다. [libreyolo-model-reference](libreyolo-model-reference.md)

| 용도 | 모델 계열 |
|---|---|
| 기본 설치 학습 예제 | YOLOv9 |
| 추가 의존성이 있는 후보 | RF-DETR |
| 다른 검출 후보 | YOLOX, YOLOv7, YOLO-NAS, RTMDet, PicoDet, DEIM, D-FINE, EdgeCrafter, RT-DETR |
| 추론 전용 예시 | DETR, Faster R-CNN, RetinaNet, SSD, FCOS, CenterNet |

YOLOv9 학습 예제의 모델 ID는 `yolo9-t`다.
가중치 파일명은 `LibreYOLO9t.pt`다.
RF-DETR은 설치 시 `rfdetr` 옵션을 확인한다.
다른 후보는 모델별 학습 지원과 의존성을 확인한다. [libreyolo-model-reference](libreyolo-model-reference.md)

## 모델별 검출 데이터 형식

이 표는 위 보행자 검출 후보를 다룬다.
LibreYOLO 1.8.0 공식 문서를 기준으로 정리했다.
모델별 학습 예제와 공통 검출 형식을 대조했다.
표의 형식은 검출 작업에만 적용한다.
실제 학습은 YOLOX와 YOLOv9-P2만 확인했다.
[공통 데이터 형식](https://www.libreyolo.com/docs/reference/dataset-formats)
작업별 규격은 [LibreYOLO 데이터셋 형식](libreyolo-dataset-formats.md)을 참고한다.

| 모델 계열 | 검출 학습 데이터 형식 | 모델 문서 |
|---|---|---|
| YOLOv9 | YOLO TXT 또는 COCO JSON + YAML | [YOLOv9](https://www.libreyolo.com/docs/models/yolov9) |
| RF-DETR | YOLO TXT 또는 COCO JSON + YAML | [RF-DETR](https://www.libreyolo.com/docs/models/rf-detr) |
| YOLOX | YOLO TXT 또는 COCO JSON + YAML | [YOLOX](https://www.libreyolo.com/docs/models/yolox) |
| YOLOv7 | YOLO TXT 또는 COCO JSON + YAML | [YOLOv7](https://www.libreyolo.com/docs/models/yolov7) |
| YOLO-NAS | YOLO TXT 또는 COCO JSON + YAML | [YOLO-NAS](https://www.libreyolo.com/docs/models/yolo-nas) |
| RTMDet | YOLO TXT 또는 COCO JSON + YAML | [RTMDet](https://www.libreyolo.com/docs/models/rtmdet) |
| PicoDet | YOLO TXT 또는 COCO JSON + YAML | [PicoDet](https://www.libreyolo.com/docs/models/picodet) |
| DEIM | YOLO TXT 또는 COCO JSON + YAML | [DEIM](https://www.libreyolo.com/docs/models/deim) |
| D-FINE | YOLO TXT 또는 COCO JSON + YAML | [D-FINE](https://www.libreyolo.com/docs/models/d-fine) |
| EdgeCrafter | YOLO TXT 또는 COCO JSON + YAML | [EdgeCrafter](https://www.libreyolo.com/docs/models/edgecrafter) |
| RT-DETR | YOLO TXT 또는 COCO JSON + YAML | [RT-DETR](https://www.libreyolo.com/docs/models/rt-detr) |
| DETR, Faster R-CNN, RetinaNet, SSD, FCOS, CenterNet | 학습 형식 해당 없음. LibreYOLO에서 추론 전용 | [모델 목록](https://www.libreyolo.com/docs/models) |

검출 TXT는 이미지마다 라벨 파일 하나를 쓴다.
각 줄은 `class_id cx cy width height` 순서다.
좌표와 크기는 원본 이미지 기준으로 0~1로 정규화한다.
YAML에는 데이터 경로, 분할, 클래스 이름을 적는다.
COCO JSON을 쓸 때는 YAML에 `annotations`를 지정한다.
[데이터셋 학습 문서](https://www.libreyolo.com/docs/train/datasets)

> [!warning] 작업별 라벨 차이
> 검출용 경계 상자에는 관절점과 윤곽 정보가 없다.
> 자세 추정, 인스턴스 분할, 회전 상자 검출은 작업별 형식을 확인한다.
> RF-DETR과 EdgeCrafter는 여러 작업을 지원한다.
> 같은 계열이라도 가중치와 작업을 함께 확인한다.
> [데이터 형식](https://www.libreyolo.com/docs/reference/dataset-formats), [RF-DETR](https://www.libreyolo.com/docs/models/rf-detr), [EdgeCrafter](https://www.libreyolo.com/docs/models/edgecrafter)

## 설치 버전 확인

프로젝트 루트에서 학습 컨테이너의 패키지 버전을 조회한다.

```sh
docker compose run --rm lab python -c 'from importlib.metadata import version; print(version("libreyolo"))'
```
