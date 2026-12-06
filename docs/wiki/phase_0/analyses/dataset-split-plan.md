---
type: analysis
version: "0.2.0"
tags: [dataset, split, preprocessing, coco]
sources: ["wiki/phase_0/analyses/raw-manifest.md", "wiki/phase_0/entities/aihub-101-cctv.md"]
created: 2026-11-16
updated: 2026-12-06
---

# 데이터셋 분할 계획 — AI Hub 101 Bbox와 110

보행자 검출용 데이터셋을 나누고 만드는 계획이다.

> [!note] 상태 (2026-11-29)
> 분할 방법, 클래스, 라벨 형식, 저장 경로는 결정했다.
> `v2` 장소 배정 안(4.1절)은 큰 장소 6곳 이상 조건을 반영했다. 최종 검토 전이다.
> 배경 비율과 카메라별 상한은 미정이다(7절).
> `mini`와 전체 `v2` 데이터셋의 생성과 1 epoch 학습을 확인했다(8절).

## 1. 쓰는 데이터

| 데이터셋 | 첫 과제에서 | 이유 |
|---|---|---|
| [aihub-101-cctv](../entities/aihub-101-cctv.md) Bbox | 쓴다 | CCTV 시점이고 보행자 상자가 있다 |
| [aihub-101-cctv](../entities/aihub-101-cctv.md) Tracking, Segmantation | 쓰지 않는다 | Phase 4의 후보다 |
| [aihub-095-accident](../entities/aihub-095-accident.md) | 쓰지 않는다 | 상자 라벨이 없다 |
| [aihub-110-child-zone](../entities/aihub-110-child-zone.md) | 쓴다 | 어린이 보호구역 CCTV의 사람 상자가 있다 |

## 2. 문제: 공식 구분은 카메라가 겹친다

- AI Hub의 Validation 카메라 45대는 모두 Training에도 있다. (출처: [aihub-101-cctv 3.1절](../entities/aihub-101-cctv.md#31-규모))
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

1. Training과 Validation의 라벨을 합친다. 합계는 이미지 163,913장, 장소 37곳, 카메라 70대다(라벨 기준).
2. 장소마다 보행자가 있는 이미지 수를 센다.
3. 장소를 train, val, test에 배정한다. 목표 비율은 보행자가 있는 이미지 기준으로 70%, 15%, 15%다.
4. 배정할 때 다음을 맞춘다.
   - 세 묶음 모두에 `BC` 카메라와 `SC` 카메라가 들어간다.
   - 세 묶음 모두에 1920x1080과 1280x720 이미지가 들어간다.
   - `val`과 `test`에 보행자 이미지 500장 이상인 장소를 각각 6곳 이상 둔다(`v2` 조건).
   - `BC`, `SC` 밖의 카메라 종류(`AY`)가 있는 장소는 `train`에 둔다.
5. 배정 결과를 `configs/data/aihub101-ped-v2.splits.yaml`에 적는다. 이 파일을 git에 올린다.
6. test는 Phase 3의 최종 평가에만 쓴다. 학습 중 모델 선택에는 val만 쓴다.

배정은 시드를 고정한 지역 탐색(이동·맞교환)으로 만든다.
결과 목록은 파일로 고정한다. 다시 실행해도 같은 결과가 나온다.

```bash
docker compose run --rm lab python scripts/propose_splits.py
```

### 4.1 배정 안 (`v2`, 검토 전)

기준: [원본 manifest](raw-manifest.md)의 `matched` 행. 파일: `configs/data/aihub101-ped-v2.splits.yaml` (2026-11-24, 시드 0, `min_locations=6`, `min_person_images=500`).

> [!note] 갱신됨 (2026-11-29)
> `v1` 안은 val이 4곳뿐이었다.
> 그중 `범박터널-범박1교방향`은 보행자 이미지가 9장이다(4.2절).
> 보행자 이미지가 충분한 val 장소는 3곳뿐이었다. 그래서 `v2`로 바꿨다.
> `v1` 파일(`aihub101-ped-v1.splits.yaml`)은 비교용으로 남긴다.

| 분할 | 장소 | 카메라 | 이미지 | 보행자가 있는 이미지 | 비율 |
|---|---:|---:|---:|---:|---:|
| train | 25곳 | 50대 | 119,340장 | 54,293장 | 70.0% |
| val | 6곳 | 10대 | 25,794장 | 11,635장 | 15.0% |
| test | 6곳 | 10대 | 18,767장 | 11,634장 | 15.0% |
| 합계 | 37곳 | 70대 | 163,901장 | 77,562장 | 100% |

- 세 분할 모두에 `BC`, `SC` 카메라가 있다.
- 세 분할 모두에 1080과 720 높이 이미지가 있다.
- 장소 이름 목록은 분할 파일에 있다.

입력은 101 Bbox의 `1.Training`과 `2.Validation`이다.
110은 아직 넣지 않았다. 110을 넣으면 이 표를 다시 만든다.
`missing_media` 4건과 `ambiguous` 12건은 뺐다. ([raw-manifest](raw-manifest.md))

### 4.2 장소별 수

기준: 4.1절과 같은 manifest의 `matched` 행(`v2` 배정). 분할 안에서는 보행자가 있는 이미지가 많은 순서다.
"보행자 이미지"는 보행자가 있는 이미지 수다. 해상도는 이미지 높이다.

| 분할 | 장소 | 카메라 | BC/SC | 이미지 | 보행자 이미지 | 해상도 |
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
- `v2`에서는 val 6곳과 test 6곳 모두 보행자 이미지가 500장 이상이다(최소 val `사단사거리` 602장, test `부천IC 자동차매매단지 앞` 721장).
- val의 720 이미지는 `갑천교네거리`, test의 720 이미지는 `연구단지네거리`에 있다.
- 범계 두 곳(`AY` 카메라, 합계 11장)은 `train`에 고정했다.
- 장소마다 이미지 수가 1장~14,062장이다.

> [!question] 인접 장소
> 이름으로 보면 대전, 부천, 안양 지명이 섞여 있다. 이 구분은 추정이다.
> `v2`에서는 `충대오거리`와 `충대서문네거리`가 둘 다 `train`에 들어갔다.
> 다만 부천 시내 장소는 train·val·test에 나뉘어 있다. 현재 배정 조건에는 지역이 없다.

## 5. 데이터셋 만들기

### 5.1 입력 파일 찾기

[원본 manifest](raw-manifest.md)에서 실제 파일 대응 결과를 확인한다.

1. 각 분할의 JSON을 읽어 이미지 목록을 만든다.
2. 분할, 카메라 ID, 파일 이름으로 JPG를 찾는다.
3. JPG가 없거나 후보가 여러 개면 기록한다.
4. JPG는 복사하지 않는다. 원본 경로를 그대로 쓴다.

입력 경로는 [aihub-101-cctv 2절](../entities/aihub-101-cctv.md#2-폴더-구조)을 따른다.

### 5.2 거르는 기준

| 항목 | 제안 |
|---|---|
| 클래스 | 보행자 1개. 원본 7번을 COCO 카테고리 `person`으로 바꾼다 |
| 오토바이(자전거) 6번 | 넣지 않는다 |
| 보행자가 없는 이미지 | 분할마다 이미지의 10%를 배경 이미지로 넣는다(`background_ratio` 기본값, 미정) |
| 날씨, 시간대 | 거르지 않는다. `manifest.csv`에 기록만 한다 |

### 5.3 라벨 변환

라벨 형식은 COCO JSON으로 정한다(2026-11-21). YOLO TXT는 쓰지 않는다. 이유: [ADR-0001](../../../adr/adr-0001-coco-json-labels.md).
YOLO TXT는 이미지 옆 `labels/` 폴더가 필요하다. 원본은 읽기 전용이라 쓸 수 없다.
LibreYOLO 규격은 [데이터셋 형식](../concepts/libreyolo-dataset-formats.md#공통-yaml)을 참고한다.

- 분할마다 JSON 파일 1개를 만든다.
- `images`에 이미지마다 `id`, `file_name`, `width`, `height`를 적는다.
- `annotations`에 상자마다 `id`, `image_id`, `category_id`, `bbox`, `area`, `iscrowd: 0`을 적는다.
- `categories`에는 `{"id": 1, "name": "person"}` 1개만 둔다.
- `[x1, y1, x2, y2]` 픽셀 값을 `bbox: [x, y, w, h]` 픽셀 값으로 바꾼다. 정규화하지 않는다.
- `area`는 `w * h`로 적는다.
- `file_name`은 `data/raw/` 기준 상대 경로로 적는다.
- 경로 앞에 데이터셋 폴더 이름을 넣는다. 110을 섞어도 루트가 같다.
- 이미지 크기는 이미지 파일에서 읽는다. 라벨에 크기가 없다.
- 이미지 밖으로 나간 좌표는 잘라 낸다.
- 잘라 낸 뒤 `w` 또는 `h`가 0 이하인 상자는 버리고 기록한다.
- 배경 이미지는 `images`에만 넣고 `annotations`에는 넣지 않는다.

### 5.4 결과 구조

```text
data/processed/aihub101-ped-v2/
├── annotations/{train,val,test}.json
├── manifest.csv     이미지 1장이 1행
├── issues.csv       버린 항목과 이유
└── metadata.yaml    생성 명령, 인수, 분할별 수

configs/data/
├── aihub101-ped-v2.yaml          LibreYOLO에 넘기는 데이터셋 YAML. 생성 파일이다. git 대신 DVC로 추적한다
└── aihub101-ped-v2.splits.yaml   장소별 분할 목록. git에 올린다
```

생성 명령은 다음과 같다.

```bash
docker compose run --rm lab python scripts/build_coco.py [name=N fraction=F overwrite=true]
```

- `name` 기본값은 `aihub101-ped-v2`이다.
- 새 데이터셋 이름은 `person-v<번호>` 형식을 쓴다. `v3`부터 쓴다. 축소본은 `person-v<번호>-mini`다.
  원본 출처는 이름에 넣지 않는다. `metadata.yaml`의 `dataset_folder`에 원본 폴더 이름이 남는다.
  [ADR-0004](../../../adr/adr-0004-short-run-dataset-names.md)
- `fraction`은 보행자 이미지를 뽑는 비율이다. 기본값은 1.0이다.
- `background_ratio`, `seed` 기본값은 0.1, 0이다.

`issues.csv`의 `issue` 값은 다음과 같다.

| 값 | 의미 |
|---|---|
| `ambiguous` | 원본 manifest에서 후보가 여러 개인 항목. 넣지 않는다 |
| `missing_media` | 라벨에 대응하는 JPG가 없는 항목. 넣지 않는다 |
| `empty_box` | 잘라 낸 뒤 `w` 또는 `h`가 0 이하인 상자. 버린다 |

- 이미지는 복사하지 않는다. 원본 경로가 이미 겹치지 않는다.
- YAML의 `path`는 `/app/data/processed/<이름>`이다. `annotations`는 `path` 기준 경로다.
- YAML의 `train`, `val`, `test`는 모두 `/app/data/raw`로 적는다.
- LibreYOLO는 이 루트와 `file_name`을 이어서 이미지를 읽는다.
- 저장 위치가 바뀌면 `data/raw/` 링크만 고친다.
- HDD가 너무 느리면 이미지를 SSD로 복사한다. 그때는 YAML 루트만 바꾼다.
- YAML의 `names`는 `{0: person}`으로 적는다. COCO의 카테고리 이름과 같아야 한다.
- 폴더 이름에 버전(`v2`)을 넣는다. 거르는 기준이나 분할 안을 바꾸면 다음 버전(`v3`)을 새로 만든다.
- 같은 이름이 있으면 `build_coco.py`가 버전을 올린다. `overwrite=true`면 덮어쓴다.
- 실행 스크립트를 단계별로 나눈 이유: [ADR-0002](../../../adr/adr-0002-scripts-by-output-stage.md).

`manifest.csv`는 이미지 정보를 모은 표다. 이미지 1장이 1행이다. LibreYOLO는 이 파일을 읽지 않는다.
`width`와 `height`는 COCO `images` 항목과 같은 값을 쓴다.

| 열 | 내용 | 값 예 |
|---|---|---|
| `file_name` | `data/raw/` 기준 원본 경로 | `101.교통문제_.../01.데이터/.../xxx.jpg` |
| `split` | 분할 | `train`, `val`, `test` |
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

혼합 비율과 프레임 추출 간격은 전처리에서 정한다.
110의 평가 영상은 두 모델의 학습에서 제외한다.

## 7. 정해야 할 것

- [x] 분할 방법: 장소 단위(C)로 정했다.
- [x] 클래스: 보행자 1개(`person`)로 정했다.
- [x] 저장 경로: 결과는 `data/processed/`, 임시 파일은 `data/interim/`에 둔다. 이미지는 복사하지 않는다.
  - 학습 결과는 `outputs/runs/`에 둔다. 기록 규격은 [mlflow-tracking-spec](../../requirements/mlflow-tracking-spec.md)을 따른다.
- [ ] `v2` 장소 배정 안(4.1절) 최종 검토와 고정.
  - 큰 장소 6곳 이상 조건(`min_locations=6`, `min_person_images=500`)과 `AY` 카메라 `train` 고정은 반영했다.
  - 부천 시내 인접 장소를 한 묶음으로 볼지 정한다(4.3절).
- [ ] 배경 이미지의 비율. 현재 기본값은 10%다.
- [ ] 같은 카메라의 프레임 수에 상한을 둘지. 카메라마다 1장~7,064장으로 차이가 크다. 현재 상한은 없다.
- [ ] HDD 원본 읽기를 유지할지, SSD로 복사할지. `smoke-v2` 기준 1 epoch에 약 22분 걸린다(8.4절).

## 8. mini 검증 결과 (2026-11-24)

### 8.1 생성

명령: `build_coco --name aihub101-ped-mini --fraction 0.065 --overwrite` (당시 형식)

현재 형식: `python scripts/build_coco.py name=aihub101-ped-mini fraction=0.065 overwrite=true`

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
> 같은 조건으로 `scripts/train.py`를 다시 실행했다(2026-11-29).
> 결과는 `outputs/runs/yolox-s_aihub101-ped-mini/`에 있다.
> val mAP50 0.429, mAP50-95 0.183, mAP_small 0.027, 약 107초다.

- 작은 보행자의 mAP가 낮다. [aihub-101-cctv 3.5절](../entities/aihub-101-cctv.md#35-보행자-상자의-크기)의 상자 크기와 맞는다.

### 8.3 주의할 점

- `--cache disk`를 쓰지 않는다. 이미지 옆에 `.npy`를 쓰려다 실패한다. 원본은 읽기 전용이다.
- 가중치는 프로젝트 루트의 `weights/`에 내려받는다. git에서 제외한다.
- `weights/LibreYOLOXs.pt`는 DVC로 추적한다. ([dvc-tracking](../entities/dvc-tracking.md))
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
- 100 epoch 기준 약 37시간이 걸린다. 본격 학습 전에 SSD 복사 여부를 검토한다.

## 9. 확인하지 않은 것

- 110 데이터의 COCO 변환.
