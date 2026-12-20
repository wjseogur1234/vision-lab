---
type: record
version: "0.2.6"
tags: [dataset, aihub, cctv, bbox, tracking, segmentation]
phase: [0]
sources: ["wiki/GLOSSARY.md"]
created: 2026-11-16
updated: 2026-12-21
---

# AI Hub 101 — 교통문제 해결을 위한 CCTV 교통 데이터(시내도로)

보행자 검출에는 시내도로 CCTV의 `교통안전(Bbox)`를 쓴다.
원본 Validation 카메라 45대는 모두 Training에도 있다.
같은 장소가 학습과 검증에 걸치지 않도록 [장소별로 다시 나눈다](../../plans/phase_0/data/dataset-split-plan.md#3-분할-방법-비교).

> [!note] 근거
> 2026-11-20에 `data/raw/`의 파일을 확인했다.

## 1. 위치와 용량

접근 경로는 `data/raw/101.교통문제_해결을_위한_CCTV_교통_데이터(시내도로)/01.데이터/`다.
원본 폴더는 읽기만 한다.

전체 디스크 사용량은 336 GiB다(`du -shL` 기준).

## 2. 폴더 구조

두 분할에 Bbox, Tracking, Segmantation이 있다.
`Segmantation`은 원본 폴더 이름이다.

| 종류 | Bbox 폴더 내 경로 |
|---|---|
| 이미지 | `2.원천데이터/<장소 폴더>/<장소>/<카메라ID>/*.jpg` |
| 라벨 | `1.라벨링데이터_230510_add/1.라벨링데이터/<장소>/<카메라ID>/*.json` |

경로에는 장소 이름이 두 번 나올 수 있다.
Training Tracking에는 `2.원천데이터_230522_add/`도 있다.
Validation Tracking 라벨은 장소 폴더 없이 카메라 폴더에 있다.

### 2.1 실제 파일 수

| 하위 데이터 | Training JPG / JSON | Validation JPG / JSON |
|---|---:|---:|
| Bbox | 145,694 / 70 | 18,211 / 45 |
| Tracking | 286,199 / 6 | 23,546 / 1 |
| Segmantation | 24,691 / 61 | 1,028 / 39 |

Training Tracking JPG 수는 추가분 31,200장을 포함한다.
Bbox의 JPG와 라벨 대응은 [원본 manifest](../../specs/data/raw-manifest.md#2026-11-24-생성-결과)에 있다. 163,901장이 1대1로 연결됐다.

## 3. 교통안전(Bbox)

### 3.1 규모

아래 표는 라벨 JSON에 등록된 수다.
등록된 이미지 163,913장과 [실제 JPG](#21-실제-파일-수) 163,905장은 집계 기준이 다르다.
[대응표](../../specs/data/raw-manifest.md#2026-11-24-생성-결과)에서 양쪽이 1대1로 맞는 수는 163,901장이다.
누락된 원본과 후보가 여러 개인 항목을 따로 확인한다.

| | Training | Validation |
|---|---|---|
| 장소 | 37곳 | 30곳 |
| 카메라 | 70대 | 45대 |
| 이미지 | 145,701장 | 18,212장 |
| 원본 보행자 라벨이 있는 이미지 | 69,230장 | 8,340장 |
| 전체 상자 | 1,662,454개 | 225,357개 |
| 보행자 상자 | 247,269개 | 31,294개 |
| 촬영 구간(`meta`) | 2,986개 | 1,526개 |

- Validation의 카메라 45대는 모두 Training에도 있다. 이 점이 분할 방법을 정한다. ([dataset-split-plan 2절](../../plans/phase_0/data/dataset-split-plan.md#2-문제-공식-구분은-카메라가-겹친다))
- 카메라 1대의 이미지 수(Training): 최소 1장, 중앙값 1,928장, 최대 7,064장.

### 3.2 클래스

원본의 ‘보행자’는 7번이다. 가공한 COCO의 사람 범주는 1번이다.
모델의 [사람 클래스](../../GLOSSARY.md#검출-대상과-라벨)는 0번이다.
아래 표는 원본 라벨 기준이다.

| ID | 이름 | Training 상자 | Validation 상자 |
|---|---|---|---|
| 1 | 승용차 | 1,140,186 | 156,113 |
| 2 | 소형버스 | 5,357 | 644 |
| 3 | 대형버스 | 70,421 | 9,001 |
| 4 | 트럭 | 162,683 | 24,096 |
| 5 | 대형 트레일러 | 1,736 | 106 |
| 6 | 오토바이(자전거) | 34,802 | 4,103 |
| 7 | 보행자 | 247,269 | 31,294 |
| 8 | 분류없음 | 0 | 0 |

### 3.3 라벨 JSON 형식

COCO와 비슷하지만 표준과 다르다. 최상위 키는 `info`, `images`, `annotations`, `categories`, `guideline`, `meta`다.

```json
{
  "images": [
    {"id": 369411, "file_name": "BC2000201/20201017_140001_S_23166.jpg",
     "meta_id": 3237, "frame_value": 23166}
  ],
  "annotations": [
    {"id": 369411, "image_id": 369411,
     "bbox": [[1058.2, 355.3, 1110.9, 399.4], [626.2, 533.1, 660.8, 625.0]],
     "category_id": [1, 7],
     "tracking_id": [], "segmentation": [], "area": 0.0, "iscrowd": "Y"}
  ],
  "categories": [{"id": 7, "name": "보행자"}],
  "meta": [
    {"id": 3221, "camera_id": "BC2000201", "date": "2020-10-14", "time": "1:59:58",
     "weather": "Sunny", "time_space": "새벽", "resolution": "FHD", "fps": 10}
  ]
}
```

예시의 `category_id`는 `[1, 7]`이다.
`bbox`에서 같은 순서로 두 번째 상자를 고르면 보행자 좌표를 얻는다.
[라벨 변환](../../plans/phase_0/data/dataset-split-plan.md#53-라벨-변환) 후에는 `[626.2, 533.1, 34.6, 91.9]`가 된다.
마지막 두 값은 너비와 높이(px)다.

아래 표는 원본 필드와 표준 COCO의 차이를 보여 준다.

| 항목 | 이 데이터 | 표준 COCO |
|---|---|---|
| `annotations` 1개 | 이미지 1장의 상자 전체 | 상자 1개 |
| `bbox` | 상자 목록. 상자는 `[x1, y1, x2, y2]` 픽셀 | `[x, y, w, h]` |
| `category_id` | 목록. `bbox`와 순서가 같다 | 숫자 1개 |
| `images`의 `width`, `height` | 없다 | 있다 |

- 이미지 크기가 라벨에 없다. COCO JSON의 `width`, `height`를 채우려면 이미지 파일에서 크기를 읽어야 한다.
- 좌표가 이미지 밖으로 나간 예가 있다. 높이 1080인 이미지에서 `y2 = 1085.77`이 나왔다.
- `images[].meta_id`가 `meta[].id`를 가리킨다.

> [!question] `guideline`
> 좌표 목록이 들어 있다. 예: `[[0.0, 0.0, 0.0, 244.0, 1920.0, 248.0, 1920.0, 0.0, 0.0, 0.0]]`.
> 라벨링에서 제외한 영역으로 보인다. 확인하지 않았다.
> 2026-11-24에 Bbox JSON 115개를 확인했다.
> - 59개 파일에는 `guideline` 값이 있다. 나머지 56개는 빈 목록이다.
> - 값은 `x, y` 쌍이 이어진 다각형이다. 점 수는 파일마다 다르다.
> - 이 59개 파일의 보행자 상자 148,879개 중 4,217개(2.8%)는 중심이 다각형 안에 있다.
> - 다각형 안에도 상자가 있다. 그래서 "제외 영역"인지 단정할 수 없다. 학습에서는 쓰지 않는다.

### 3.4 촬영 조건 (`meta`)

기준: 촬영 구간(`meta`) 수.

| 항목 | Training | Validation |
|---|---|---|
| 날씨 | Sunny 2,193 / Rainy 451 / Cloudy 236 / Foggy 53 / Snow 53 | Sunny 1,212 / Rainy 209 / Cloudy 86 / Foggy 19 |
| 시간대 | 오전 997 / 낮 856 / 오후 792 / 새벽 341 | 오전 502 / 낮 438 / 오후 388 / 새벽 198 |
| 해상도 | FHD 1,823 / HD 1,161 / 빈 값 2 | FHD 1,067 / HD 459 |

`meta`에는 `week_day`, `crosswalk`, `blocked`, `height`, `light`, `lines`, `direction`, `road_type`, `address`도 있다.

### 3.5 보행자 상자의 크기

원본 해상도에서 측정한 상자 높이(픽셀)다.
평가의 [소형 보행자](../../GLOSSARY.md#조건별-평가와-오류-분석)는 평가 이미지의 상자 넓이로 구분한다.

| 분위 | Training | Validation |
|---|---|---|
| 10% | 24.6 | 24.6 |
| 50% | 49.9 | 44.5 |
| 90% | 128.4 | 116.5 |

보행자가 작다. 학습 입력 크기가 성능에 크게 영향을 줄 것이다.

## 4. 교통안전(Tracking)

- `tracking_id`가 있는 연속 프레임이다.
- Validation 라벨에는 이미지 37,200장이 등록돼 있다.
- Validation에 실제 JPG는 23,546장 있다.
- 2026-11-16에는 이전 경로의 원천 ZIP이 열리지 않았다.

## 5. 교통안전(Segmantation)

- `bbox`는 비어 있다.
- `segmentation`에 다각형 좌표가 있다.
- Validation 라벨에는 이미지 3,087장이 등록돼 있다.

## 6. 이 프로젝트에서의 쓰임

| 하위 데이터 | 쓰임 |
|---|---|
| Bbox | Phase 0~2에서 보행자 검출에 쓴다 |
| Tracking | Phase 3(vision task 확장)의 후보다 |
| Segmantation | Phase 3(vision task 확장)의 후보다 |

관련 데이터셋: [aihub-095-accident](aihub-095-accident.md), [aihub-110-child-zone](aihub-110-child-zone.md)
