---
type: plan
version: "0.3.1"
status: 진행
tags: [dataset, split, preprocessing, coco]
phase: [0]
sources: ["wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/specs/data/raw-manifest.md", "wiki/records/datasets/aihub-101-cctv.md", "wiki/records/datasets/aihub-110-child-zone.md", "wiki/specs/adr/adr-0007-video-frames-image-root.md", "wiki/specs/adr/adr-0008-resized-ssd-training-copy.md", "wiki/GLOSSARY.md", "wiki/records/datasets/dataset-migration-results.md", "../configs/prep/build_coco.yaml"]
created: 2026-11-16
updated: 2026-12-29
---

# 데이터셋 분할 계획 — AI Hub 101 Bbox와 110

기존 모델을 비교할 때는 학습에 쓴 `train`을 그대로 둔다.
101은 같은 장소를, 110은 같은 촬영 묶음을 한 분할에 둔다.
그래야 같은 장면이 학습과 검증 양쪽에 들어가는 일을 줄일 수 있다.

> [!note] 2026-12-20 변경
> [2분할](../../../overview.md#42-분할)의 최초 목표는 양성 이미지 기준 train 70%, val 30%다.
> 평가용 v2는 기존 val과 test를 합쳤다.
> 이 중 학습 영상과 연결된 촬영 묶음을 제외했다.
> 제외 뒤 비율을 다시 맞추지 않았다.
> 아래 3분할 배정은 기존 실험을 재현할 때 쓴다.
> [검증 결과](../../../records/experiments/baseline-evaluation-report.md#2분할-v2-검증-결과)

## 현재 검증셋을 준비하는 방법

기존 보고서의 혼합 v2는 `multisource-person-long640-filtered-s2-v1`이다.
110 전용 v2는 `aihub110-person-100k-long640-filtered-s2-v1`이다.
[이전 이름과 현재 경로](../../../records/datasets/dataset-migration-results.md#1-이전-이름과-현재-폴더)를 대조한다.

| 시작점 | 절차 | 보존할 항목 |
|---|---|---|
| v2 포인터와 로컬 캐시가 있다 | [DVC 복원](../../../specs/data/dvc-tracking.md#2분할-v2) 후 이미지 링크를 확인한다 | 공유 원본 이미지 |
| 학습 때 쓴 기존 3분할이 있다 | [val과 test 통합](../../../../../scripts/data/merge_validation.py) 후 [검증 촬영 묶음 제외](../../../../../scripts/data/filter_validation.py)를 적용한다 | train 라벨과 이미지, 원본 3분할 |
| 원자료로 새 실험을 만든다 | 4~6절을 참조해 [새로 생성](../../../../../README.md#원본에서-새로-만들기)한다 | 기존 평가용 버전과 실행 기록 |

| 이름에 `v2`가 있는 경우 | 확인할 내용 |
|---|---|
| `aihub101-ped-v2` | 101 장소 배정안이다. [장소별 수](#42-장소별-수)를 검토한다 |
| `detect-person-all-640-2split-v2` | 혼합 평가용 가공본이다. train 70,169장과 val 29,730장을 [검사 결과](../../../records/experiments/baseline-evaluation-report.md#2분할-v2-검증-결과)와 대조한다 |

원본에서 표본을 다시 추출하면 기존 학습 때의 표본과 달라질 수 있다.
[제외 정책](../../../../../configs/prep/exclusions/aihub110-duplicates-v1.yaml)과
[결과 확인 절차](../../../../../README.md#기존-학습을-유지한-평가용-v2)를 참조한다.

101 단독 배정은 [4절](#4-분할-절차), 혼합 배정은 [6절](#6-ai-hub-110-사용-계획)에 있다.
[데이터 분할](../../../GLOSSARY.md#데이터-분할) · [가공 데이터셋](../../../GLOSSARY.md#가공-데이터셋)

> [!note] 상태 (2026-11-29)
> 분할 방법, 클래스, 라벨 형식, 저장 경로는 결정했다.
> `v2` 장소 배정 안(4.1절)은 큰 장소 6곳 이상 조건을 반영했다. 최종 검토 전이다.
> 배경 비율과 카메라별 상한은 미정이다(7절).
> `mini`와 전체 `v2` 데이터셋의 생성과 1 epoch 학습을 확인했다(8절).

> [!note] 갱신됨 (2026-12-07)
> 101과 110을 합친 `detect-person-all`을 만들었다(6절).
> 110은 촬영 묶음 단위로 나눈다. MP4만 있는 영상은 프레임을 추출했다.
> 배정 방법은 지금의 지역 탐색을 유지한다(4.4절).

## 1. 쓰는 데이터

| 데이터셋 | 첫 과제에서 | 이유 |
|---|---|---|
| [aihub-101-cctv](../../../records/datasets/aihub-101-cctv.md) Bbox | 쓴다 | CCTV 시점이고 보행자 상자가 있다 |
| [aihub-101-cctv](../../../records/datasets/aihub-101-cctv.md) Tracking, Segmantation | 쓰지 않는다 | Phase 3의 후보다 |
| [aihub-095-accident](../../../records/datasets/aihub-095-accident.md) | 쓰지 않는다 | 상자 라벨이 없다 |
| [aihub-110-child-zone](../../../records/datasets/aihub-110-child-zone.md) | 쓴다 | 어린이 보호구역 CCTV의 사람 상자가 있다 |

## 2. 문제: 공식 구분은 카메라가 겹친다

- AI Hub의 Validation 카메라 45대는 모두 Training에도 있다. (출처: [aihub-101-cctv 3.1절](../../../records/datasets/aihub-101-cctv.md#31-규모))
- 고정 CCTV는 카메라가 같으면 배경이 같다.
- 공식 구분을 그대로 쓰면 모델이 배경을 외워도 검증 점수가 높게 나온다.
- 이 점수는 새 카메라에서의 성능을 알려 주지 못한다.

## 3. 분할 방법 비교

| 방법 | 나누는 단위 | 측정하는 것 | 문제 |
|---|---|---|---|
| A. 공식 구분 | AI Hub가 정한 대로 | 같은 카메라의 다른 프레임 | 배경이 겹친다. 점수가 부풀려진다 |
| B. 카메라 단위 | 카메라 ID | 새 카메라 | 한 장소의 카메라들이 같은 장면을 찍을 수 있다 |
| C. 장소 단위 | 장소 이름 | 새 장소 | 장소가 37곳뿐이라 비율을 정확히 맞추기 어렵다 |
| D. 날짜 단위 | 촬영 날짜 | 같은 카메라의 다른 날 | 배경이 겹친다 |

**결정: C. 장소 단위.**

- 이 프로젝트의 목적은 처음 보는 CCTV에서도 보행자를 찾는 것이다. C가 이 목적에 가장 가깝다.
- 같은 영상에서 뽑은 비슷한 프레임도 한쪽에만 들어간다.

## 4. 분할 절차

아래 1~6번과 4.1~4.4절은 기존 3분할의 설계 근거다.
현재 [2분할 배정](../../../../../configs/prep/splits/aihub101-ped-v2-2split.splits.yaml)은 기존 train을 유지한다.

1. Training과 Validation의 라벨을 합친다. 합계는 이미지 163,913장, 장소 37곳, 카메라 70대다(라벨 기준).
2. 장소마다 원본 보행자 라벨이 있는 이미지 수를 센다.
3. 장소를 `train`, `val`, `test`에 배정한다. 목표는 양성 이미지 수 기준 70%, 15%, 15%다.
4. 배정할 때 다음을 맞춘다.
   - 세 묶음 모두에 `BC` 카메라와 `SC` 카메라가 들어간다.
   - 세 묶음 모두에 1920x1080과 1280x720 이미지가 들어간다.
   - `val`과 `test`에 양성 이미지 500장 이상인 장소를 각각 6곳 이상 둔다(`v2` 조건).
   - `BC`, `SC` 밖의 카메라 종류(`AY`)가 있는 장소는 `train`에 둔다.
5. 배정 결과를 `configs/prep/splits/aihub101-ped-v2.splits.yaml`에 적는다. 이 파일을 git에 올린다.
6. test는 Phase 2의 최종 평가에만 쓴다. 학습 중 모델 선택에는 val만 쓴다.

배정은 시드를 고정한 지역 탐색(이동·맞교환)으로 만든다.
결과 목록은 파일로 고정한다. 다시 실행해도 같은 결과가 나온다.
분할 안 문서는 `src/data/split_locations.py`의 `location_plan()`이 만든다.
현재 [배정 제안 설정](../../../../../configs/prep/propose_splits.yaml)은 양성 이미지 기준 train 70%, val 30%다.
아래 명령은 새 2분할 후보를 `*-2split-proposal.splits.yaml`에 쓴다.
기본 변환은 검토한 `*-2split.splits.yaml`을 읽는다.

```bash
docker compose run --rm lab python scripts/data/propose_splits.py
```

### 4.1 배정 안 (`v2`, 검토 전)

기준: [원본 대응표](../../../specs/data/raw-manifest.md)의 `matched` 행. 파일: `configs/prep/splits/aihub101-ped-v2.splits.yaml` (2026-11-24, 시드 0, `min_locations=6`, `min_person_images=500`).

> [!note] 갱신됨 (2026-11-29)
> `v1` 안은 val이 4곳뿐이었다.
> 그중 `범박터널-범박1교방향`은 양성 이미지가 9장이다(4.2절).
> 양성 이미지가 충분한 val 장소는 3곳뿐이었다. 그래서 `v2`로 바꿨다.
> `v1` 파일(`aihub101-ped-v1.splits.yaml`)은 비교용으로 남긴다.

| 분할 | 장소 | 카메라 | 이미지 | 양성 이미지 | 비율 |
|---|---:|---:|---:|---:|---:|
| train | 25곳 | 50대 | 119,340장 | 54,293장 | 70.0% |
| val | 6곳 | 10대 | 25,794장 | 11,635장 | 15.0% |
| test | 6곳 | 10대 | 18,767장 | 11,634장 | 15.0% |
| 합계 | 37곳 | 70대 | 163,901장 | 77,562장 | 100% |

- 세 분할 모두에 `BC`, `SC` 카메라가 있다.
- 세 분할 모두에 1080과 720 높이 이미지가 있다.
- 장소 이름 목록은 분할 파일에 있다.

입력은 101 Bbox의 `1.Training`과 `2.Validation`이다.
이 표는 101 단독 배정이다. 혼합 데이터셋은 101 장소도 다시 배정했다. [6.4절](#64-detect-person-all-구성)
`missing_media` 4건과 `ambiguous` 12건은 뺐다. ([raw-manifest](../../../specs/data/raw-manifest.md))

### 4.2 장소별 수

기준: 4.1절과 같은 manifest의 `matched` 행(`v2` 배정). 분할 안에서는 양성 이미지가 많은 순서다.
이 표의 양성 이미지 수는 원본 보행자 라벨 기준이다. 해상도는 이미지 높이다.

| 분할 | 장소 | 카메라 | BC/SC | 이미지 | 양성 이미지 | 해상도 |
|---|---|---:|---|---:|---:|---|
| train | 소방서사거리 | 1 | 1/0 | 8,477 | 5,753 | 1080 |
| train | 원골네거리 | 4 | 0/4 | 14,062 | 5,631 | 1080 |
| train | 충대서문네거리 | 4 | 0/4 | 9,990 | 4,895 | 1080 |
| train | 김가네 상동점 앞 (홈플러스 진입로 앞) | 1 | 1/0 | 4,854 | 4,586 | 1080 |
| train | 원종 철골공영주차장 (마사회) | 1 | 1/0 | 4,599 | 3,981 | 1080 |
| train | 진터지하차도 | 4 | 0/4 | 10,289 | 3,832 | 1080/720 |
| train | 신한은행 중동점 부근 | 1 | 1/0 | 4,195 | 3,755 | 1080 |
| train | 충대오거리 | 5 | 0/5 | 4,286 | 3,202 | 1080/720 |
| train | 소신여객 앞 | 1 | 1/0 | 3,317 | 2,879 | 1080 |
| train | 디아뜨갤러리 앞 (포도마을 맞은편) | 1 | 1/0 | 3,336 | 2,808 | 1080 |
| train | 용반네거리 | 4 | 0/4 | 8,255 | 2,286 | 1080/720 |
| train | 과학공원네거리 | 4 | 0/4 | 10,345 | 2,164 | 1080/720 |
| train | 멀뫼사거리 | 1 | 1/0 | 2,505 | 1,971 | 1080 |
| train | 보강센트럴빌 2차 앞 | 1 | 1/0 | 2,509 | 1,775 | 1080 |
| train | 부천남부역 공영주차장 | 1 | 1/0 | 2,033 | 1,555 | 1080 |
| train | 계룡대교네거리 | 4 | 0/4 | 7,464 | 1,138 | 1080 |
| train | 유성네거리 | 4 | 0/4 | 3,012 | 1,133 | 1080/720 |
| train | 현대블루핸즈 소사점 부근 | 1 | 1/0 | 675 | 471 | 1080 |
| train | 넘말사거리 | 1 | 1/0 | 2,331 | 287 | 1080 |
| train | 중동IC하부(판교진출) | 1 | 1/0 | 1,653 | 74 | 1080 |
| train | 오정물류단지(하행) | 1 | 1/0 | 2,984 | 66 | 1080 |
| train | 삼정고가교 | 1 | 1/0 | 3,804 | 34 | 1080 |
| train | 범박터널-범박1교방향 | 1 | 1/0 | 4,354 | 9 | 1080 |
| train | 범계사거리 | 1 | 0/0 | 10 | 7 | 1080 |
| train | 범계역사거리 | 1 | 0/0 | 1 | 1 | 1080 |
| val | 갑천교네거리 | 5 | 0/5 | 11,292 | 4,607 | 1080/720 |
| val | 아이쇼핑 앞 | 1 | 1/0 | 3,386 | 2,704 | 1080 |
| val | 중동사거리 | 1 | 1/0 | 4,687 | 1,372 | 1080 |
| val | 국민은행 심곡점 앞 | 1 | 1/0 | 2,216 | 1,241 | 1080 |
| val | 소사역앞 | 1 | 1/0 | 1,594 | 1,109 | 1080 |
| val | 사단사거리 | 1 | 1/0 | 2,619 | 602 | 1080 |
| test | 연구단지네거리 | 5 | 0/5 | 7,734 | 4,291 | 1080/720 |
| test | 소사회주로삼거리 | 1 | 1/0 | 2,722 | 2,171 | 1080 |
| test | LG전자 부천랜드점 부근 | 1 | 1/0 | 2,627 | 2,103 | 1080 |
| test | 역곡남부역사거리 | 1 | 1/0 | 1,436 | 1,319 | 1080 |
| test | 웨스턴파크 (부천역전우체국 건너편) | 1 | 1/0 | 1,314 | 1,029 | 1080 |
| test | 부천IC 자동차매매단지 앞 | 1 | 1/0 | 2,934 | 721 | 1080 |

### 4.3 배정 안에서 확인한 점

- `SC` 장소는 카메라가 4~5대다. `BC` 장소는 카메라가 1대다.
- `v2`에서는 val 6곳과 test 6곳 모두 양성 이미지가 500장 이상이다(최소 val `사단사거리` 602장, test `부천IC 자동차매매단지 앞` 721장).
- val의 720 이미지는 `갑천교네거리`, test의 720 이미지는 `연구단지네거리`에 있다.
- 범계 두 곳(`AY` 카메라, 합계 11장)은 `train`에 고정했다.
- 장소마다 이미지 수가 1장~14,062장이다.

> [!question] 인접 장소
> 이름으로 보면 대전, 부천, 안양 지명이 섞여 있다. 이 구분은 추정이다.
> `v2`에서는 `충대오거리`와 `충대서문네거리`가 둘 다 `train`에 들어갔다.
> 다만 부천 시내 장소는 train·val·test에 나뉘어 있다. 현재 배정 조건에는 지역이 없다.

### 4.4 배정 도구 비교 (2026-12-07)

범용 분할 도구를 쓸지 검토했다. 지금 방식을 유지한다.

| 방법 | 장소 단위 | 4절 조건 | 비율 기준 | 판단 |
|---|---|---|---|---|
| sklearn `train_test_split` | 아니다. 이미지 단위다 | 보지 않는다 | 이미지 수 | 쓰지 않는다. 같은 장소가 여러 분할에 들어간다 |
| sklearn `GroupShuffleSplit` | 맞다 | 보지 않는다 | 장소 수 | 쓰지 않는다. 장소 크기 차이로 비율이 흔들린다 |
| sklearn `StratifiedGroupKFold` | 맞다 | 라벨 1개의 분포만 맞춘다 | fold 수 | 쓰지 않는다. 카메라 종류와 해상도를 함께 맞추지 못한다 |
| ID 해시 분할 | 맞다 | 보지 않는다 | 해시 값 | 쓰지 않는다. 그룹이 수천 개 이상일 때 맞는다 |
| 지역 탐색(현재) | 맞다 | 벌점으로 지킨다 | 양성 이미지 수 | 쓴다 |

지금 방식은 다음과 같다. 코드는 `src/data/split_locations.py`의 `propose()`다.

1. 4절 조건을 어긴 수를 벌점으로 센다.
2. 양성 이미지 수의 비율 오차를 센다.
3. 벌점을 먼저 비교하고, 같으면 오차를 비교한다.
4. 무작위 배정에서 시작한다. 장소 이동과 맞교환을 반복한다.
5. 더 나아지지 않으면 멈춘다. 이 과정을 200번 한다.
6. 벌점 0인 안 중 오차가 가장 작은 안을 고른다.

- 장소는 37곳이다. 장소마다 이미지가 1장~14,062장이다(4.2절).
- Bbox 수는 목표에 없다. 그래서 분할마다 Bbox 수가 다를 수 있다(6.5절).
- 어느 방법이든 배정 결과는 파일로 고정한다. LibreYOLO는 YAML과 라벨 파일만 받는다.
- sklearn 결과에 조건 검사를 더하면 지금 코드와 같은 일을 한다.
- 데이터 출처가 계속 늘면 해시 분할을 다시 검토한다.
- 110의 촬영 묶음 배정은 6.1절을 따른다.

## 5. 데이터셋 만들기

### 5.1 입력 파일 찾기

[원본 대응표](../../../specs/data/raw-manifest.md)에서 실제 파일 대응 결과를 확인한다.

1. 각 분할의 JSON을 읽어 이미지 목록을 만든다.
2. 분할, 카메라 ID, 파일 이름으로 JPG를 찾는다.
3. JPG가 없거나 후보가 여러 개면 기록한다.
4. JPG는 복사하지 않는다. 원본 경로를 그대로 쓴다.

입력 경로는 [aihub-101-cctv 2절](../../../records/datasets/aihub-101-cctv.md#2-폴더-구조)을 따른다.

### 5.2 거르는 기준

| 항목 | 적용 기준 |
|---|---|
| 사람 클래스 | 101의 ‘보행자’ 7번을 COCO `person` 1번으로 바꾼다. 모델의 클래스 번호는 0이다 |
| 오토바이(자전거) 6번 | 넣지 않는다 |
| 배경 이미지 | 유효한 사람 상자 0개. 기본 목표 비율은 출처별·분할별 10%다. 최종 비율은 미정이다 |
| 날씨, 시간대 | 거르지 않는다. `manifest.csv`에 기록만 한다 |

### 5.3 라벨 변환

원본은 읽기 전용이라 이미지 옆에 라벨을 쓸 수 없다.
그래서 [ADR-0001](../../../specs/adr/adr-0001-coco-json-labels.md)에서 COCO JSON을 선택했다(2026-11-21).
LibreYOLO 규격은 [데이터셋 형식](../../../records/libreyolo/libreyolo-dataset-formats.md#공통-yaml)을 참고한다.

예를 들어 이미지 안에 있는 보행자 상자 `[10, 20, 30, 80]`을 변환한다.
왼쪽 위 좌표는 `(10, 20)`이다.
너비는 30 − 10 = 20 px, 높이는 80 − 20 = 60 px이다.
COCO에는 `bbox: [10, 20, 20, 60]`과 `area: 1200`을 적는다.

- 분할마다 JSON 파일 1개를 만든다.
- `images`에 이미지마다 `id`, `file_name`, `width`, `height`를 적는다.
- `annotations`에 상자마다 `id`, `image_id`, `category_id`, `bbox`, `area`, `iscrowd: 0`을 적는다.
- `categories`에는 `{"id": 1, "name": "person"}` 1개만 둔다.
- `[x1, y1, x2, y2]` 픽셀 값을 `bbox: [x, y, w, h]` 픽셀 값으로 바꾼다. 정규화하지 않는다.
- `area`는 `w * h`로 적는다.
- `file_name`은 이미지 루트 기준 상대 경로다. 101 단독 데이터셋의 루트는 `data/raw/`다.
- 혼합 데이터셋과 해상도 축소본은 각각의 `images/`를 기준으로 한다.
- 이미지 크기는 이미지 파일에서 읽는다. 라벨에 크기가 없다.
- 이미지 밖으로 나간 좌표는 잘라 낸다.
- 잘라 낸 뒤 `w` 또는 `h`가 0 이하인 상자는 버리고 기록한다.
- 배경 이미지는 `images`에만 넣고 `annotations`에는 넣지 않는다.
- 상자를 모두 버린 이미지도 배경 이미지 후보가 된다.
  라벨 파일과 연결되지 않은 이미지는 제외한다.
  [변환 코드](../../../../../src/data/build_coco.py) · [배경 이미지](../../../GLOSSARY.md#검출-대상과-라벨)

### 5.4 결과 구조

```text
data/processed/full/aihub101-person-s2-location-v1/
├── annotations/{train,val}.json
├── manifest.csv     이미지 1장이 1행
├── issues.csv       버린 항목과 이유
└── metadata.yaml    생성 명령, 인수, 분할별 수

configs/data/
└── aihub101-person-s2-location-v1.yaml  LibreYOLO에 넘기는 데이터셋 YAML

configs/prep/splits/
└── aihub101-ped-v2-2split.splits.yaml   장소별 분할 목록. Git에 올린다
```

위 구조는 [기존 101 표준본](../../../specs/data/dvc-tracking.md#101-사본-통합)이다.
릴리스와 같은 폴더에 다시 생성하지 않는다.
아래 명령으로 생성 설정만 확인한다.

```bash
docker compose run --rm lab python scripts/data/build_coco.py --cfg job --resolve
```

- [기본 설정](../../../../../configs/prep/build_coco.yaml)은 `name=null`, `release=1`이다.
  새로 생성하면 `release.yaml`에 생성 작업 ID와 지문을 기록한다.
- 표본은 [스모크 생성 예시](../../../../../README.md#원본에서-새로-만들기)를 따른다.
  이전 `name=person-mini-2split` 방식의 자동 번호는 릴리스 버전과 구분한다.
  원본 폴더는 `metadata.yaml`의 `dataset_folder`에서 확인한다.
- `fraction`은 양성 이미지를 뽑는 비율이다. 기본값은 1.0이다.
- `background_ratio`, `seed` 기본값은 0.1, 0이다.

`issues.csv`의 `issue` 값은 다음과 같다.

| 값 | 의미 |
|---|---|
| `ambiguous` | 원본 대응표에서 후보가 여러 개인 항목. 넣지 않는다 |
| `missing_media` | 라벨에 대응하는 JPG가 없는 항목. 넣지 않는다 |
| `empty_box` | 잘라 낸 뒤 `w` 또는 `h`가 0 이하인 상자. 버린다 |

- 101 단독 데이터셋은 원본 이미지를 복사하지 않는다.
- YAML의 `path`는 전체 데이터는 `/app/data/processed/full/<이름>`, 작동 확인용 표본은 `/app/data/processed/smoke/<이름>`이다. `annotations`는 `path` 기준 경로다.
- 101 단독 2분할의 `train`과 `val`에는 `/app/data/raw`를 적는다. 기존 3분할만 `test`를 포함한다.

> [!note] 갱신됨 (2026-12-07)
> 여러 출처를 합친 `detect-person-all`은 루트가 다르다.
> 루트는 `data/processed/full/<이름>/images/`다. 6.4절과 [ADR-0007](../../../specs/adr/adr-0007-video-frames-image-root.md)을 본다.

- LibreYOLO는 이 루트와 `file_name`을 이어서 이미지를 읽는다.
- 해상도 축소본은 이미지와 경계 상자 좌표를 함께 줄인다.
  2026-12-07에 SSD에 `detect-person-all-640`을 만들었다. [ADR-0008](../../../specs/adr/adr-0008-resized-ssd-training-copy.md)
- YAML의 `names`는 `{0: person}`으로 적는다. COCO의 카테고리 이름과 같아야 한다.
- 결과 폴더나 학습용 YAML 이름이 겹치면 `-v2`부터 빈 번호를 찾는다. `overwrite=true`면 덮어쓴다.
- 실행 스크립트를 단계별로 나눈 이유: [ADR-0002](../../../specs/adr/adr-0002-scripts-by-output-stage.md).

`manifest.csv`는 이미지 정보를 모은 표다. 이미지 1장이 1행이다. LibreYOLO는 이 파일을 읽지 않는다.
`width`와 `height`는 COCO `images` 항목과 같은 값을 쓴다.

| 열 | 내용 | 값 예 |
|---|---|---|
| `file_name` | `data/raw/` 기준 원본 경로 | `101.교통문제_.../01.데이터/.../xxx.jpg` |
| `split` | 분할 | `train`, `val`. 기존 3분할에만 `test`가 있다 |
| `location` | 장소 | 원본의 장소 이름 |
| `camera` | 카메라 ID | `BC01` |
| `weather` | 날씨 | `sunny`, `rainy`, `cloudy`, `foggy`, `snow` |
| `time_of_day` | 시간대 | `dawn`, `morning`, `day`, `afternoon` |
| `width` | 이미지 너비 (픽셀) | `1920`, `1280` |
| `height` | 이미지 높이 (픽셀) | `1080`, `720` |
| `num_persons` | 보행자 상자 수 | `3` |
| `source_split` | AI Hub 원본 분할 | `1.Training` |
| `label_file` | 101 폴더 기준 라벨 JSON 경로 | `01.데이터/.../xxx.json` |
| `label_image_id` | 라벨 JSON의 `images[].id` | `368617` |

값 규칙은 다음과 같다. 코드로 바로 거르고 셀 수 있게 한다.

- 범주 값은 영어 소문자로 적는다.
- `weather`는 원본 `weather` 값을 소문자로 바꾼다.
- `time_of_day`는 원본 `time_space` 값을 바꾼다.

| 원본 `time_space` | `time_of_day` |
|---|---|
| 새벽 | `dawn` |
| 오전 | `morning` |
| 낮 | `day` |
| 오후 | `afternoon` |

- 표에 없는 원본 값은 `unknown`으로 적고 로그에 남긴다.
- `width`, `height`는 원본 `resolution`이 아니라 이미지 파일에서 읽는다. 원본 `resolution`에는 빈 값이 있다.
- `num_persons`는 변환 후 남은 상자 수다.
- 파일은 UTF-8, 쉼표 구분, 첫 행 열 이름으로 쓴다.

- `file_name`은 COCO `images` 항목의 `file_name`과 같은 값을 쓴다. 이 열로 두 파일을 잇는다.
- `manifest.csv`는 COCO JSON과 같은 실행에서 만든다. 두 파일이 어긋나지 않게 한다.
- `manifest.csv`를 손으로 고치지 않는다. 바꿔야 하면 변환을 다시 실행한다.
- `lab`에서 만들고 분할을 검증한다. 분할마다 `BC`/`SC` 카메라와 두 해상도가 있는지 센다.
- 학습에서는 결과를 읽는다. 평가 결과와 이어서 조건별 성능을 본다.

### 5.5 진행 순서

1. 작은 데이터셋(`mini`, 약 5,000장)을 먼저 만든다. 변환 코드와 불러오기를 빨리 확인한다. (완료, 8.1~8.2절)
2. 확인이 끝나면 전체(`v2`)를 만든다. (완료, 8.4절)

## 6. AI Hub 110 사용 계획

> [!note] 갱신됨 (2026-12-07)
> 1~3번과 5번을 `detect-person-all`에 반영했다(6.1~6.4절).
> 4번의 촬영 장소는 확인하지 못했다. 대신 촬영 묶음 단위로 나눈다.
> 7~8번을 위해 출처별 test 파일을 만들었다. 6번의 비교 학습은 아직 하지 않았다.
> 영상당 표본 수는 K=38로 정했다(6.2절).

110은 101과 촬영 환경과 해상도가 다르다.
영상의 연속 프레임은 서로 비슷하다.
현재 데이터에는 라벨과 이미지가 없는 짝도 있다.

1. `driveway_walk`의 JPG와 XML 대응을 먼저 확인한다.
2. 대응이 확인된 `person` 상자를 COCO 카테고리 ID 1로 변환한다. YAML의 모델 클래스 ID는 0이다.
3. 같은 영상의 프레임은 한 분할에 둔다.
4. 촬영 장소를 확인할 수 있으면 장소 단위로 나눈다.
5. 연속 프레임은 일정 간격으로 뽑는다.
6. 101 기준 모델과 101·110 혼합 학습 모델을 비교한다.
7. 두 모델에 같은 평가 묶음을 쓴다.
8. 101과 110의 평가 결과를 각각 기록한다.

혼합 비율과 영상당 표본 수는 전처리에서 정한다.
110의 평가 영상은 두 모델의 학습에서 제외한다.

### 6.1 촬영 묶음 단위 분할

- 110에는 장소 정보가 없다. 그래서 촬영 시각으로 묶는다.
- 촬영 묶음은 영상 이름 앞의 `YYYY_MM_DD_HH_MM`이다. 예: `2020_11_09_13_25`.
- 같은 시각의 A/B 카메라 영상은 같은 묶음이다. 그래서 같은 분할에 들어간다.
- 카메라 종류와 해상도 조건은 없다. 해상도는 모두 3840×2160이다.
- 배정은 차례로 한다. 탐색하지 않는다. 코드는 `propose_capture_groups()`다.
  `capture_plan()`이 이 함수를 불러 분할 안의 `child_zone` 항목을 만든다.
  1. 양성 이미지가 많은 묶음부터 배정한다. 같은 수는 시드 0으로 섞은 순서를 따른다.
  2. 목표 비율에 가장 모자란 분할에 넣는다.
  3. 양성 이미지가 없는 묶음은 전체 이미지 수로 판단한다.
- 양성 이미지 수는 6.2절의 샘플링 뒤 값이다.
- 통합 분할은 출처마다 난수열이 다르다. 101 장소는 `101:<seed>`, 110 촬영 묶음은 `110:<seed>`다.
  101만 나눌 때는 `seed` 값을 그대로 쓴다.
- 결과는 `configs/prep/splits/detect-person-all.splits.yaml`의 `child_zone`에 있다.

| 분할 | 촬영 묶음 | 영상 | 이미지 | 양성 이미지 | 배경 이미지 |
|---|---:|---:|---:|---:|---:|
| train | 162 | 259 | 9,842 | 9,488 | 354 |
| val | 35 | 56 | 2,128 | 2,034 | 94 |
| test | 35 | 56 | 2,128 | 2,037 | 91 |
| 합계 | 232 | 371 | 14,098 | 13,559 | 539 |

### 6.2 프레임 샘플링

- 영상마다 K장을 같은 간격으로 뽑는다. K는 `frames_per_video`다.
- 프레임 번호를 정렬한다. `i × 프레임 수 ÷ K`번째를 고른다(i = 0~K−1).
- 영상의 프레임이 K장보다 적으면 모두 쓴다.
- 지금 K는 38이다. 371개 영상 모두 38장씩이다.
- K=38은 전체 100,000장 이상을 맞추려고 정했다(2026-12-07, 사용자 결정).
- 처음에는 K=33으로 만들었다. MP4만 있는 영상을 복구하면서 38로 바꿨다.

### 6.3 MP4 프레임 복구

- `fall_down_3`~`fall_down_10`의 영상 89개는 MP4에서 프레임을 가져온다.
- 6.2절의 38장만 JPG로 추출한다. 3,382장, 7.2 GiB다.
- 위치는 `data/processed/full/aihub110-frames/<행동>/<영상>/<영상>_<XML 번호>.jpg`다.
- 추출 스크립트는 분할 안의 K와 폴더 이름을 읽는다.
- 폴더가 이미 있으면 멈춘다. 영상 규격(3840×2160, 15 fps, 450프레임)이 다르면 멈춘다.
- 대응 규칙과 확인 방법: [aihub-110-child-zone 7절](../../../records/datasets/aihub-110-child-zone.md#7-mp4-프레임-대응)
- 매칭 결과와 남은 불일치: [raw-manifest](../../../specs/data/raw-manifest.md#2026-12-07-110-재생성-결과)
- 추출과 이미지 루트를 정한 이유: [ADR-0007](../../../specs/adr/adr-0007-video-frames-image-root.md) (제안)

### 6.4 `detect-person-all` 구성

기준: `data/processed/full/detect-person-all/metadata.yaml` (2026-12-07 생성).
분할 안: `detect-person-all.splits.yaml`, `background_ratio=0.1`, `fraction=1.0`, `seed=0`.

아래는 2026-12-07의 3분할 생성 순서다.
현재 [혼합 배정 제안](../../../../../configs/prep/sources/detect-person-all.yaml)은 새 2분할 후보를 쓴다.
검토한 2분할을 쓰려면 `splits@split_plan=detect-person-all-2split.splits name=detect-person-all-2split`을 지정한다.

```text
docker compose run --rm lab python scripts/data/propose_splits.py sources=detect-person-all
docker compose run --rm lab python scripts/data/extract_child_frames.py
docker compose run --rm lab python scripts/data/build_coco.py splits@split_plan=detect-person-all.splits name=detect-person-all
```

- `propose_splits.py`는 101 장소와 110 촬영 묶음을 함께 배정한다.
- `reuse_locations: false`라서 101 장소도 새로 배정했다. `true`면 기존 101 배정을 유지한다.
  - 유지 조건은 `reuse_location_plan()`이 검사한다.
  - 101 manifest, `ratios`, `seed`가 기존 분할 안과 같아야 한다. `child_zone` 설정도 있어야 한다.
  - 조건이 하나라도 다르면 멈춘다. 이때 분할 안 파일은 바꾸지 않는다.
- 101 장소는 train 23곳, val 6곳, test 8곳이다. 장소 목록은 분할 파일에 있다.

| 출처 | 분할 | 양성 이미지 | 배경 이미지 | 이미지 | Bbox |
|---|---|---:|---:|---:|---:|
| 101 | train | 54,294 | 6,033 | 60,327 | 202,782 |
| 101 | val | 11,634 | 1,293 | 12,927 | 53,480 |
| 101 | test | 11,634 | 1,293 | 12,927 | 22,278 |
| 110 | train | 9,488 | 354 | 9,842 | 37,297 |
| 110 | val | 2,034 | 94 | 2,128 | 6,127 |
| 110 | test | 2,037 | 91 | 2,128 | 8,622 |

| 분할 | 이미지 | 배경 이미지 | Bbox | 비율 |
|---|---:|---:|---:|---:|
| train | 70,169 | 6,387 | 240,079 | 70.0% |
| val | 15,055 | 1,387 | 59,607 | 15.0% |
| test | 15,055 | 1,384 | 30,900 | 15.0% |
| 합계 | 100,279 | 9,158 | 330,586 | 100% |

110 이미지의 원천은 다음과 같다.

| 원천 | train | val | test | 합계 | 영상 |
|---|---:|---:|---:|---:|---:|
| 원본 JPG | 7,524 | 1,596 | 1,596 | 10,716 | 282 |
| MP4 추출 프레임 | 2,318 | 532 | 532 | 3,382 | 89 |

결과 폴더는 다음과 같다.

```text
data/processed/full/detect-person-all/
├── images/                     폴더 링크만 있다
│   ├── 101.교통문제_해결을_위한_CCTV_교통_데이터(시내도로)   → data/raw/의 같은 이름
│   ├── 110.어린이_보호구역_내_어린이_도로보행_위험행동_영상_데이터 → data/raw/의 같은 이름
│   └── aihub110-frames         → data/processed/full/aihub110-frames
├── annotations/
│   ├── {train,val,test}.json
│   └── test-101.json, test-110.json   출처별 test
├── manifest.csv
├── issues.csv
└── metadata.yaml
```

- YAML의 `train`, `val`, `test`는 `/app/data/processed/full/detect-person-all/images`다.
- 원본 이미지의 `file_name`은 기존처럼 데이터셋 폴더 이름으로 시작한다.
- 추출 프레임의 `file_name`은 `aihub110-frames/`로 시작한다.
- `test-101.json`과 `test-110.json`은 `test.json`을 출처별로 나눈 것이다.
- 추가 열과 `images/` 링크 대상은 `src/data/build_coco.py`의 `dataset_layout()`이 정한다.
- `manifest.csv`에 열 5개를 더했다.
  - `source`: `101` 또는 `110`
  - `video_id`: 110 영상 이름
  - `media_type`: `image` 또는 `video_frame`
  - `source_clip`: 추출 프레임의 MP4 경로(110 폴더 기준)
  - `mp4_index`: 추출한 MP4 프레임 번호(0부터)
- `issues.csv`: 101은 `ambiguous` 12, `empty_box` 7, `missing_media` 4건이다.
  110은 `missing_media` 18,373, `missing_label` 30,301, `ambiguous_video` 900건이다.

표본 데이터셋 `detect-person-all-mini`는 `fraction=0.065`로 만들었다. 6,581장이다.

| 분할 | 이미지 | 배경 이미지 | Bbox |
|---|---:|---:|---:|
| train | 4,607 | 461 | 15,751 |
| val | 987 | 99 | 3,935 |
| test | 987 | 99 | 1,987 |

### 6.5 확인한 점

- 110의 배경 이미지가 목표 10%보다 적다.
  - 목표 대비 train 354/1,054장, val 94/226장, test 91/226장이다.
  - 110은 유효한 사람 상자가 없는 프레임이 적다. 후보를 모두 넣었다.
- 101의 val과 test는 양성 이미지가 11,634장으로 같다.
  - Bbox는 val 53,480개, test 22,278개다.
  - 배정 목표는 양성 이미지 수다. Bbox 수는 보지 않는다(4.4절).
  - val 6곳은 `v2`의 test 6곳과 같다. Bbox 수도 `v2` test와 같다(8.4절).
- K=33 생성본과 K=38 생성본의 101 선택은 같다. 파일 목록과 Bbox 수의 해시로 확인했다.
- 표본 데이터셋으로 1에폭 스모크 학습을 마쳤다. 당시 경로는 `outputs/smoke/run-003`이고 상태는 `completed`였다.
- 스모크 중 추출 프레임 파일을 읽은 것을 확인했다.

## 7. 정해야 할 것

- [x] 101은 장소별로 나눈다. 110은 촬영 묶음별로 나눈다.
- [x] 클래스: 보행자 1개(`person`)로 정했다.
- [x] 결과는 `data/processed/`, 중간 파일은 `data/interim/`에 둔다. 원본 해상도 이미지는 링크로 읽는다.
  - 학습 작업 폴더는 `outputs/workspace/detect/<시각>/`에 둔다. 기록 규격은 [mlflow-tracking-spec](../../../specs/tracking/mlflow-tracking-spec.md)을 따른다.
- [ ] `v2` 장소 배정 안(4.1절) 최종 검토와 고정.
  - 큰 장소 6곳 이상 조건(`min_locations=6`, `min_person_images=500`)과 `AY` 카메라 `train` 고정은 반영했다.
  - 부천 시내 인접 장소를 한 묶음으로 볼지 정한다(4.3절).
- [ ] 배경 이미지의 비율. 현재 기본값은 10%다.
- [ ] 같은 카메라의 프레임 수에 상한을 둘지. 카메라마다 1장~7,064장으로 차이가 크다. 현재 상한은 없다.
- [x] HDD 원본 대신 SSD의 640 해상도 축소본으로 학습한다(2026-12-07). [ADR-0008](../../../specs/adr/adr-0008-resized-ssd-training-copy.md)
- [ ] 110의 배경 이미지 부족을 어떻게 다룰지. 지금은 있는 만큼만 넣는다(6.5절).
- [ ] 추출 프레임과 이미지 루트 링크 방식 승인. [ADR-0007](../../../specs/adr/adr-0007-video-frames-image-root.md)은 제안 상태다.

## 8. mini 검증 결과 (2026-11-24)

### 8.1 생성

명령: `build_coco --name aihub101-ped-mini --fraction 0.065 --overwrite` (당시 형식)

현재의 [표본 생성](#54-결과-구조)은 2분할이다. 아래 표는 당시 3분할 수치다.

| 분할 | 이미지 | 배경 이미지 | 보행자 상자 |
|---|---:|---:|---:|
| train | 3,921장 | 392장 | 13,426개 |
| val | 841장 | 84장 | 2,241개 |
| test | 839장 | 84장 | 2,405개 |

`issues.csv` 기록: `ambiguous` 12, `missing_media` 4, `empty_box` 7.

### 8.2 학습 확인

LibreYOLO 1.8.0으로 1 epoch를 학습했다.

```bash
docker compose run --rm lab libreyolo train --data configs/data/aihub101-ped-mini.yaml \
  --model yolox-s --epochs 1 --cache false \
  --project outputs/runs --name smoke-mini
```

| 항목 | 값 |
|---|---|
| 모델 | `yolox-s`, 입력 640, batch 16 |
| 학습 시간 | 약 72초/epoch (약 54장/초) |
| val mAP50 | 0.445 |
| val mAP50-95 | 0.212 |
| val mAP_small | 0.029 |

- 이 수치는 동작 확인용이다. 성능 비교에 쓰지 않는다.
> [!note] 갱신됨 (2026-12-05)
> `smoke-mini`의 결과 폴더는 지금 없다. 위 수치는 이 문서에만 남아 있다.
> 같은 조건으로 `scripts/training/train.py`를 다시 실행했다(2026-11-29).
> 결과는 `outputs/runs/yolox-s_aihub101-ped-mini/`에 있다.
> val mAP50 0.429, mAP50-95 0.183, mAP_small 0.027, 약 107초다.

- 작은 보행자의 mAP가 낮다. [aihub-101-cctv 3.5절](../../../records/datasets/aihub-101-cctv.md#35-보행자-상자의-크기)의 상자 크기와 맞는다.

### 8.3 주의할 점

- `--cache disk`를 쓰지 않는다. 이미지 옆에 `.npy`를 쓰려다 실패한다. 원본은 읽기 전용이다.
- 가중치는 프로젝트 루트의 `weights/`에 내려받는다. git에서 제외한다.
- `weights/LibreYOLOXs.pt`는 DVC로 추적한다. ([dvc-tracking](../../../specs/data/dvc-tracking.md))
- 다음 경고는 무시한다.
  - `No images found for split ... at /app/data/raw`. COCO 경로로 이미지를 읽으므로 학습에 문제가 없다.
  - 로그 경로에 `//`가 보이는 표시.
  - `faster_coco_eval`이 없다는 경고. 2026-11-30부터 `fast-eval` 옵션으로 설치해 나오지 않는다.

### 8.4 전체 `v2` 검증 결과 (2026-11-24)

기준: `data/processed/aihub101-ped-v2/metadata.yaml`, `outputs/runs/smoke-v2/`.
분할: `aihub101-ped-v2.splits.yaml`, `background_ratio=0.1`, `fraction=1.0`, `seed=0`.

| 분할 | 이미지 | 배경 이미지 | 보행자 상자 |
|---|---:|---:|---:|
| train | 60,326장 | 6,033장 | 194,432개 |
| val | 12,928장 | 1,293장 | 30,628개 |
| test | 12,927장 | 1,293장 | 53,480개 |

`issues.csv` 기록: `ambiguous` 12, `missing_media` 4, `empty_box` 7.

LibreYOLO 1.8.0으로 1 epoch를 학습했다(`smoke-v2`).

| 항목 | 값 |
|---|---|
| 모델 | `yolox-s`, 입력 640, batch 16, workers 4, cache false |
| 전체 시간 | 1,323초 (약 22분, 0.37시간) |
| 학습 / 검증 시간 | 학습 약 18분 18초(약 55장/초) / 검증 약 3분 45초(`pycocotools`) |
| val mAP50 | 0.351 (`0.3506`) |
| val mAP50-95 | 0.176 (`0.1761`) |
| val mAP_small | 0.032 (`0.0325`) |

- 이 수치는 HDD 원본 읽기 속도와 동작 확인용이다.
- HDD에서 100에폭을 학습할 때의 예상 시간은 약 37시간이었다.

> [!note] 갱신됨 (2026-12-07)
> SSD의 640 해상도 축소본으로 학습하기로 했다. [ADR-0008](../../../specs/adr/adr-0008-resized-ssd-training-copy.md)

## 9. 확인하지 않은 것

> [!note] 갱신됨 (2026-12-07)
> 110 데이터의 COCO 변환은 `detect-person-all`에서 했다(6.4절).

- 원본 해상도인 `detect-person-all` 전체 학습은 확인하지 않았다. 표본으로 1에폭을 확인했다.
  해상도 축소본은 [모델 5종을 100에폭까지 학습했다](../../../records/experiments/baseline-comparison-e50.md).
- 원본 해상도 `detect-person-all`을 복원한 뒤 `images/` 내부 링크를 다시 만드는 방법. DVC는 이 링크를 기록하지 않는다. ([dvc-tracking 1.1절](../../../specs/data/dvc-tracking.md#11-폴더-링크-처리-2026-12-07-확인))
- 추출 프레임과 AI Hub JPG의 화질 차이.
