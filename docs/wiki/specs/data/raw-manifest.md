---
type: spec
version: "0.2.0"
tags: [dataset, manifest, preprocessing]
phase: [0]
sources: ["wiki/records/datasets/aihub-095-accident.md", "wiki/records/datasets/aihub-101-cctv.md", "wiki/records/datasets/aihub-110-child-zone.md", "wiki/GLOSSARY.md", "../src/data/release.py", "wiki/specs/data/dataset-identity.md"]
created: 2026-11-24
updated: 2026-12-24
---

# 원본 대응표 (raw manifest) — AI Hub 095·101·110

[원본 대응표](../../GLOSSARY.md#데이터-분할)로 이미지나 영상에 맞는 라벨을 찾는다.
먼저 `match_status`를 읽고, 짝이 맞는 행에서 사람 상자 수를 확인한다.

| 행의 값 | 해석 |
|---|---|
| 101 Bbox의 `matched`, `num_persons=0` | 연결된 라벨에 보행자 상자가 없다. [배경 이미지](../../GLOSSARY.md#검출-대상과-라벨) 후보다 |
| `missing_label` | 라벨이 없어 사람 수를 모른다. 배경 이미지로 세지 않는다 |
| 095의 `matched`, `num_persons` 빈칸 | 사고 영상과 JSON이 연결됐다. 이 형식에는 사람 상자가 없다 |

원본 대응표의 `source_split`은 AI Hub가 배포한 분할이다.
가공본의 `manifest.csv`는 선택한 이미지와 실제 `split`을 기록한다.
신규 표준본은 [생성 단계](../../../../src/data/release.py)에서 `sample_id`와 `image_sha256`도 기록한다.
[데이터셋 지문](dataset-identity.md#콘텐츠-확인과-복원)은 실제 이미지와 정답을 대조한다.
가공한 학습·검증 분할과 상자 수는 [분할 계획 5.4절](../../plans/phase_0/data/dataset-split-plan.md#54-결과-구조)에서 확인한다.

## 생성

[원본 링크](../../../../README.md#환경-구성)를 준비하고 프로젝트 루트에서 실행한다.
[기본 설정](../../../../configs/prep/build_raw_manifest.yaml)은 095·101·110을 모두 읽는다.

```bash
docker compose run --rm lab python scripts/data/build_raw_manifest.py
```

결과는 `data/interim/raw-manifests/<번호>/manifest.csv`에 저장한다.
101만 준비했다면 위 명령 대신 다음 명령을 쓴다.

```bash
docker compose run --rm lab python scripts/data/build_raw_manifest.py 'dataset=[101]'
```

결과 파일은 `data/interim/raw-manifests/101/manifest.csv`다.
입력 경로와 매칭 규칙은 [생성 코드](../../../../src/data/raw_manifest.py)와 [실행 스크립트](../../../../scripts/data/build_raw_manifest.py)에 있다.

| 데이터셋 | 대상 | 매칭 기준 |
|---|---|---|
| [095](../../records/datasets/aihub-095-accident.md) | MP4와 사고 JSON | 원본 분할과 확장자를 뺀 파일명 |
| [101](../../records/datasets/aihub-101-cctv.md) | Bbox의 JPG와 JSON 이미지 항목 | 원본 분할, 장소, 카메라, JPG 파일명 |
| [110](../../records/datasets/aihub-110-child-zone.md) | JPG 프레임과 XML. JPG가 없는 `fall_down_3`~`10`은 MP4와 XML | 원본 분할, 추가분, 행동 폴더, 영상 폴더, 확장자를 뺀 파일명. MP4는 영상 이름 |

## CSV 열과 확인 방법

| 열 | 기록 내용 |
|---|---|
| `source_split`, `batch` | 원본 분할과 추가분. 기본 묶음의 `batch`는 빈 값이다. |
| `media_type` | 이미지(`image`), 영상(`video`), 영상 프레임(`video_frame`). `video_frame`은 110 MP4에서 가져올 프레임이다. `file_name`은 MP4 경로다. |
| `file_name`, `label_file` | 각 데이터셋 폴더 기준 원본과 라벨의 상대 경로 |
| `label_image_id` | 101 JSON의 `images[].id`. 110 `video_frame`은 XML 번호(1~300)다. |
| `match_status` | 원본과 라벨의 대응 상태 |
| `location`, `camera` | 101의 장소와 카메라 |
| `action`, `video_id` | 110의 행동 폴더와 영상 이름. 095는 영상 이름만 기록한다. |
| `weather`, `time_of_day` | 101 라벨의 날씨와 시간대. 값이 없으면 `unknown`으로 기록한다. |
| `width`, `height` | JPG에서 읽은 픽셀 크기 |
| `num_persons` | 원본 보행자 라벨 수. 집계할 상자 라벨이 없으면 비워 둔다. |

| `match_status` | 의미 | 확인 방법 |
|---|---|---|
| `matched` | 원본과 라벨이 1대1로 연결됨 | 두 경로를 확인한다. |
| `missing_media` | 라벨에 대응하는 원본을 찾지 못함 | `label_file`을 확인한다. 101은 `label_image_id`로 JSON의 JPG 이름을 찾는다. |
| `missing_label` | 원본에 대응하는 라벨을 찾지 못함 | `file_name`으로 원본 경로를 확인한다. |
| `ambiguous` | 원본 또는 라벨 후보가 여러 개임 | 후보마다 한 행이 생긴다. 원본과 라벨 경로를 대조한다. |
| `ambiguous_video` | 110 영상의 라벨이 여러 벌이라 MP4와 연결하지 않음 | `video_id`로 라벨 폴더를 모두 찾아 대조한다. |

## 2026-11-24 생성 결과

수치는 생성한 CSV의 `match_status`별 행 수다.

| 데이터셋 | `matched` | `missing_media` | `missing_label` | `ambiguous` |
|---|---:|---:|---:|---:|
| 095 | 240 | 0 | 0 | 0 |
| 101 Bbox | 163,901 | 4 | 0 | 12 |
| 110 | 84,600 | 45,973 | 30,301 | 0 |

101 Bbox의 후보 중복 12행은 JPG 4개와 라벨 항목 8개다.
아래 4행은 `missing_media`다.
라벨에 적힌 JPG 이름과 이미지 ID로 누락된 원본을 찾는다.

| 원본 분할 | JPG 이름 | 라벨 이미지 ID |
|---|---|---:|
| Training | `SC0004601/20200908_060002_S_10950.jpg` | 217332 |
| Training | `SC0013302/20200907_130003_R_9450.jpg` | 226498 |
| Training | `SC0013302/20200909_060000_R_2700.jpg` | 226600 |
| Validation | `BC1000701/20201010_170000-200035_S_90830.jpg` | 283435 |

110은 원본 JPG 114,901개 중 84,600개(73.6%)를 연결했다.

| 110 묶음 | 일치 | JPG 대응 없음 | XML 대응 없음 |
|---|---:|---:|---:|
| 기본 | 19,500 | 38,102 | 27,900 |
| `0708_add` | 2,100 | 7,500 | 2,100 |
| `0915_add` | 63,000 | 371 | 301 |

110의 불일치는 기본 묶음에 가장 많다.
실제 누락과 이름 차이는 원본 경로를 대조해야 구분할 수 있다.

## 2026-12-07 110 재생성 결과

> [!note] 갱신됨 (2026-12-07)
> 110의 연결 규칙을 보완하고 원본 대응표를 다시 만들었다.
> 101 결과는 바뀌지 않았다.

보완한 규칙은 다음과 같다.

- XML만 있는 영상은 같은 이름의 MP4와 연결한다.
  대상은 `clip/fall_down_3`~`clip/fall_down_10`의 MP4다.
- 아래 조건을 모두 만족할 때만 연결한다.
  - 영상 이름의 MP4가 1개다.
  - 영상 이름의 라벨 폴더가 1개다.
  - XML `_00001`~`_00300`이 1개씩 모두 있다.
- 연결한 행은 `media_type=video_frame`이다.
  `file_name`은 MP4 경로, `label_image_id`는 XML 번호다.
- 크기는 3840×2160으로 적는다. 프레임을 추출할 때 실제 영상과 대조한다.
- 같은 추가분에서 영상과 파일 이름이 같고 행동 폴더만 다르면 연결한다.
  이번 원본에서 이 규칙으로 늘어난 행은 없다.
- XML 번호와 MP4 프레임의 대응은 [aihub-110-child-zone 7절](../../records/datasets/aihub-110-child-zone.md#7-mp4-프레임-대응)을 따른다.

수치는 110 CSV의 `match_status`별 행 수다.

| `match_status` | 2026-11-24 | 2026-12-07 |
|---|---:|---:|
| `matched` | 84,600 | 111,300 |
| `missing_media` | 45,973 | 18,373 |
| `missing_label` | 30,301 | 30,301 |
| `ambiguous_video` | - | 900 |

`matched`가 26,700행 늘었다. 영상 89개 × 300행이다.

| 행동 폴더 | 라벨 영상 | 연결한 영상 |
|---|---:|---:|
| `fall_down_3` | 15 | 14 |
| `fall_down_4` | 15 | 15 |
| `fall_down_5` | 15 | 15 |
| `fall_down_6` | 15 | 15 |
| `fall_down_7` | 7 | 7 |
| `fall_down_8` | 7 | 6 |
| `fall_down_9` | 14 | 14 |
| `fall_down_10` | 3 | 3 |
| 합계 | 91 | 89 |

`fall_down_3`과 `fall_down_8`에서 빠진 영상은 같은 영상이다(아래 `ambiguous_video`).

남은 불일치 행은 다음과 같다.

| `match_status` | 분류 | 행 |
|---|---|---:|
| `missing_media` | `jay_walk`. 원천 파일이 없다 | 18,000 |
| `missing_media` | 이름이 섞인 영상 1개(`driveway_walk_6_4`) | 300 |
| `missing_media` | 이름에 접미사가 붙은 XML. 예: `_00300.cfd48bb0.xml` | 71 |
| `missing_media` | 번호가 300을 넘는 XML | 2 |
| `missing_label` | `fighting`. 라벨이 없다 | 30,000 |
| `missing_label` | 이름이 섞인 영상 1개(`driveway_walk_6_4`) | 300 |
| `missing_label` | 이름에 접미사가 붙은 JPG | 1 |
| `ambiguous_video` | 라벨이 여러 벌인 영상 1개 | 900 |

- `driveway_walk_6_4`의 영상 1개는 JPG와 XML의 이름이 섞여 있다. 연결하지 않았다.
- `ambiguous_video`는 `2020_11_09_13_25_fall_down_sun_B_2`다.
  - 같은 영상의 라벨 300개 묶음이 3벌 있다.
  - `fall_down_3` 판본과 `fall_down_8` 판본은 마지막 19장이 다르다.
  - 두 판본의 상자를 MP4 프레임에 그려 비교했다. 맞는 판본을 정하지 못했다.
  - 그래서 이 영상은 쓰지 않는다.
