---
type: spec
version: "0.0.0-draft.7"
tags: [metadata, schema, slice-evaluation, dataset]
phase: [2]
sources: ["wiki/records/datasets/aihub-101-cctv.md", "wiki/records/datasets/aihub-110-child-zone.md", "wiki/plans/phase_0/data/dataset-split-plan.md", "wiki/plans/phase_2/roadmap/phase2-plan.md", "wiki/GLOSSARY.md"]
created: 2026-12-11
updated: 2026-12-15
---

# 메타데이터 스키마

평가 이미지와 정답 상자(GT)의 [메타데이터](../../GLOSSARY.md#조건별-평가와-오류-분석)를 정의한다.
슬라이스 평가와 정성 평가에서 이 표를 읽는다.
메타데이터는 모델·추론 결과와 따로 관리한다. 모델을 바꿔도 같은 표를 쓴다.

- [메타데이터 생성 스크립트](../../../../scripts/data/build_metadata.py)는 [추출 코드](../../../../src/data/metadata.py)를 호출한다.
- 쓰는 곳: [evaluation-protocol](../evaluation/evaluation-protocol.md), [eval-inference-architecture](../evaluation/eval-inference-architecture.md)

## 1. 원칙

- 확인할 수 없는 값은 만들지 않는다.
- 값마다 출처(`origin`)를 정한다.
- 출처가 항목을 제공하지 않으면 `missing`이다.
- 항목이 있어도 값을 읽을 수 없으면 `unknown`이다.
- 원본 데이터셋 파일은 바꾸지 않는다. 메타데이터는 별도 폴더에 쓴다.

| `origin` | 뜻 | 예 |
|---|---|---|
| `source` | 원본 라벨, `manifest.csv`, COCO JSON에 적힌 값 | `weather`, `camera` |
| `derived` | `source` 값에 정해진 규칙을 적용한 값 | `presence`, `size_bucket` |
| `inferred` | 모델이나 추정으로 만든 값 | v1에는 없다 |

| 값 | 뜻 | 예 |
|---|---|---|
| `missing` | 그 출처에는 이 항목이 없다 | 110 이미지의 `weather` |
| `unknown` | 항목은 있지만 값이 비었거나 읽지 못했다 | `data/raw`에 접근하지 못한 101의 `crosswalk` |

- `inferred` 값을 나중에 더하면 이름 끝에 `_inferred`를 붙인다. 생성 방법을 `build.json`에 적는다.
- `inferred` 값으로 `source` 값을 덮어쓰지 않는다.

## 2. 저장 위치와 파일

```text
data/processed/metadata/<데이터셋>/
├── images.csv     이미지 1장이 1행
├── objects.csv    GT 상자 1개가 1행
└── build.json     스키마 버전, 생성 명령, 입력 파일 해시, 행 수
```

- 예: `data/processed/metadata/detect-person-all-640/`
- 이 폴더는 데이터셋 폴더 밖에 둔다. 데이터셋 폴더(`data/processed/<데이터셋>/`)는 DVC가 추적한다.
- 이 폴더는 DVC로 추적하지 않는다. 스크립트로 다시 만든다.
- CSV는 UTF-8, 쉼표 구분, 첫 줄 열 이름이다.
- 행의 키는 `file_name`(이미지)과 `(split, ann_id)`(상자)다.
  COCO `image_id`는 분할 파일마다 1부터 다시 센다. 그래서 `image_id`만으로는 키가 되지 않는다.

`build.json`:

| 키 | 내용 |
|---|---|
| `schema_version` | `1` |
| `dataset` | 데이터셋 이름 |
| `created` | 생성 시각 (UTC ISO 8601) |
| `command` | 실행 명령 |
| `inputs` | 입력 파일 경로와 SHA-256 앞 12자리. `manifest.csv`, `annotations/<분할>.json` |
| `raw_meta` | 101 원본 `meta` 보강 여부. `used`, `not_accessible` |
| `rules` | `density` 경계 같은 `derived` 규칙 값 |
| `counts` | 분할별 이미지 수, 상자 수, 값별 개수 |

- 평가 도구는 `inputs` 해시가 지금 파일과 다르면 멈춘다. 메타데이터를 다시 만든다.

## 3. `images.csv`

| 열 | 값 | `origin` | 101 | 110 |
|---|---|---|---|---|
| `file_name` | COCO `file_name` | `source` | 있음 | 있음 |
| `split` | `train`, `val`, `test` | `source` | 있음 | 있음 |
| `image_id` | 그 분할 COCO 파일의 `id` | `source` | 있음 | 있음 |
| `source` | `101`, `110` | `source` | 있음 | 있음 |
| `media_type` | `image`, `video_frame` | `source` | `image` | 있음 |
| `location` | 장소 이름 | `source` | 있음 | `missing` |
| `capture_group` | 촬영 묶음 `YYYY_MM_DD_HH_MM` | `derived` (`video_id` 앞부분) | `missing` | 있음 |
| `camera` | 카메라 ID. 예: `SC0041701` | `source` | 있음 | `missing` |
| `camera_kind` | `BC`, `SC`, `AY` | `derived` (`camera` 앞 2글자) | 있음 | `missing` |
| `video_id` | 110 영상 이름 | `source` | `missing` | 있음 |
| `weather` | `sunny`, `cloudy`, `rainy`, `snow`, `foggy` | `source` | 있음 | `missing` |
| `time_of_day` | `dawn`, `morning`, `day`, `afternoon` | `source` | 있음 | `missing` |
| `width`, `height` | 평가 이미지 크기(px) | `source` | 있음 | 있음 |
| `person_count` | GT 상자 수 | `derived` | 있음 | 있음 |
| `presence` | `positive`(1개 이상), `negative`(0개) | `derived` | 있음 | 있음 |
| `density` | `none`(0), `single`(1), `multiple`(2~9), `crowd`(10 이상) | `derived` | 있음 | 있음 |
| `crosswalk` | 원본 `meta` 값 그대로 | `source` (보강) | 있음 또는 `unknown` | `missing` |
| `road_type` | 원본 `meta` 값 그대로 | `source` (보강) | 있음 또는 `unknown` | `missing` |
| `light` | 원본 `meta` 값 그대로 | `source` (보강) | 있음 또는 `unknown` | `missing` |
| `blocked` | 원본 `meta` 값 그대로 | `source` (보강) | 있음 또는 `unknown` | `missing` |
| `resolution` | 원본 `meta`의 `FHD`, `HD` | `source` (보강) | 있음 또는 `unknown` | `missing` |

- `weather`, `time_of_day`, `camera`, `location`은 `detect-person-all-640/manifest.csv`에 이미 있다.
  110 행은 이 네 열이 모두 비어 있다(2026-12-11 확인, 14,098행). 그래서 `missing`이다.
- `time_of_day`에는 밤 값이 없다. `dawn`은 원본의 `새벽`이다. 다른 값으로 바꾸지 않는다.
- 101의 `weather` 값 수(전체 86,181행): `sunny` 70,771, `rainy` 7,973, `cloudy` 3,904, `snow` 2,546, `foggy` 987.
- 보강 열 5개는 101 원본 라벨 JSON의 `meta`에서 읽는다. [aihub-101-cctv 3.4절](../../records/datasets/aihub-101-cctv.md#34-촬영-조건-meta)
  `manifest.csv`의 `label_file`, `label_image_id`로 원본 라벨을 찾는다.
  `images[].id`와 `label_image_id`가 같은 이미지를 찾는다.
  해당 이미지의 `meta_id`를 `meta[].id`와 연결한다.
  101 원본을 읽을 수 없으면 보강 열에 `unknown`을 쓴다.
- 보강 열의 값 목록은 추출할 때 센다. 값을 바꾸거나 묶지 않는다.

### 3.1 `density` 경계

val의 이미지당 GT 수(2026-12-11, 15,055장):

| GT 수 | 0 | 1 | 2~5 | 6~9 | 10 이상 |
|---|---:|---:|---:|---:|---:|
| 이미지 | 1,387 | 3,742 | 7,208 | 1,640 | 1,078 |

- `crowd`는 10개 이상으로 정했다. val에 1,078장, test에 148장이 있다.
- 경계를 바꾸면 `schema_version`을 올린다.

## 4. `objects.csv`

| 열 | 값 | `origin` |
|---|---|---|
| `file_name` | 상자가 속한 이미지 | `source` |
| `split` | 분할 | `source` |
| `image_id` | 그 분할 COCO 파일의 이미지 `id` | `source` |
| `ann_id` | 그 분할 COCO 파일의 상자 `id` | `source` |
| `x`, `y`, `w`, `h` | COCO `bbox` (px, 평가 이미지 기준) | `source` |
| `area` | COCO `area` | `source` |
| `size_bucket` | `small`, `medium`, `large` | `derived` ([evaluation-protocol 5절](../evaluation/evaluation-protocol.md#5-고정-평가-조건)의 구간) |
| `touches_border` | 상자가 이미지 가장자리 1 px 안에 닿으면 `true` | `derived` |
| `source` | `101`, `110` | `source` (이미지에서 복사) |

- 이미지 단위 값은 `objects.csv`에 복사하지 않는다. `file_name`으로 `images.csv`와 잇는다. 예외는 `source`다.
- `touches_border`는 잘린 보행자의 후보다. 가려짐이나 잘림을 확정하지 않는다.

## 5. 만들지 않는 항목

원문 지침의 후보 중 v1에서 만들지 않는 것이다.

| 후보 | 이유 |
|---|---|
| 조도 (Bright, Normal, Dark) | 원본에 없다. `light` 보강 값이 조도를 뜻하는지 확인 전이다 |
| 장면 (Crosswalk, Intersection, Road) | `crosswalk`, `road_type` 보강 값으로 대신한다. 새 분류를 만들지 않는다 |
| 가려짐 (None, Partial, Heavy) | 원본에 없다 |
| 흐림, 대비 | 추정이 필요하다(`inferred`). v1 범위 밖이다 |
| 카메라 시점 | 원본 `meta`의 `height`, `direction`이 후보다. 뜻을 확인한 뒤 더한다 |
| 101 원본 `iscrowd` 값 `Y` | 뜻을 확인하지 않았다. 가공 COCO는 모두 0이다 |

## 6. 검사

`build_metadata.py`는 쓰기 전에 다음을 확인한다. 하나라도 어기면 멈춘다.

- 분할 COCO 파일의 모든 이미지가 `images.csv`에 1번씩 있다.
- 모든 GT 상자가 `objects.csv`에 1번씩 있다.
- `person_count` 합계가 상자 수와 같다.
- 범주형 열의 값이 3절의 값 목록 안에 있다. 보강 열은 예외다.
- `missing`과 `unknown` 말고 빈 칸이 없다.
