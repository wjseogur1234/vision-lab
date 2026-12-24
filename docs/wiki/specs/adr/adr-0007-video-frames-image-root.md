---
type: adr
version: "0.1.0"
status: 제안
superseded_by:
tags: [dataset, aihub-110, video-frame, image-root, coco]
phase: [0]
sources: ["wiki/specs/adr/adr-0001-coco-json-labels.md", "wiki/plans/phase_0/data/dataset-split-plan.md", "wiki/records/datasets/aihub-110-child-zone.md", "wiki/specs/data/raw-manifest.md", "wiki/records/datasets/dataset-migration-results.md"]
created: 2026-12-07
updated: 2026-12-24
---

# ADR-0007 110 영상 프레임 추출과 데이터셋 이미지 루트

## 상태

제안 (2026-12-07)

영상에서 프레임을 복구하고 영상당 38장을 쓰는 조건은 사용자가 정했다.
검토할 부분은 원본과 추출 프레임을 한 이미지 루트에서 읽는 링크 구조다.

> [!note] 갱신됨 (2026-12-24)
> 아래 경로는 2026-12-07에 구현한 시점의 기록이다.
> [현재 경로](../../records/datasets/dataset-migration-results.md#1-이전-이름과-현재-폴더)는 `data/processed/full/aihub110-frames-v1/`이다.
> [복원 시험](../data/dvc-tracking.md#11-폴더-링크-처리-2026-12-07-확인)에서 이전 프레임 이름과 링크를 확인했다.

## 맥락

- 110의 `fall_down_3`~`fall_down_10`에는 XML만 있다. JPG가 없다.
  - 라벨 영상은 91개다. XML은 27,300개다.
  - 같은 이름의 MP4가 `clip/` 아래에 있다.
  - MP4는 3840×2160, 15 fps, 450프레임이다.
- 이 영상을 빼면 `detect-person-all`은 96,897장이다.
  - 101 86,181장과 110 영상 282개 × 38장의 합이다.
  - 목표는 100,000장 이상이다.
- [ADR-0001](adr-0001-coco-json-labels.md)은 이미지를 복사하지 않는다.
  `file_name`은 `data/raw/` 기준 경로다.
- 원본(`RAW_DATA_DIR`)은 읽기 전용이다. 원본 옆에 프레임을 쓸 수 없다.
- LibreYOLO는 YAML의 분할 루트와 `file_name`을 이어서 이미지를 읽는다.
  분할마다 루트는 1개다.
- LibreYOLO는 이미지 파일만 읽는다. MP4를 바로 읽는 입구가 없다.
- `data/raw/` 아래 항목은 링크여야 한다.
  [학습 전 검사](../../../../src/train/checks.py)에서 링크 여부를 확인한다.
- XML 번호와 MP4 프레임의 대응:
  [aihub-110-child-zone 7절](../../records/datasets/aihub-110-child-zone.md#7-mp4-프레임-대응)

[원본 대응표](../data/raw-manifest.md#2026-12-07-110-재생성-결과)에서 라벨 폴더 91개 중 89개를 MP4와 연결했다.
두 폴더는 같은 영상의 라벨 판본이 달라 제외했다.
아래 용량은 연결한 영상 89개를 기준으로 비교한다.
K는 영상 한 편에서 고를 프레임 수다.

## 선택지

| 선택지 | 장점 | 단점 |
|---|---|---|
| A. MP4만 있는 영상을 뺀다 | 코드와 경로 규칙이 그대로다 | 영상 89개를 잃는다. 96,897장으로 목표에 못 미친다 |
| B. 라벨이 있는 300프레임을 모두 추출한다 | K를 바꿔도 다시 추출하지 않는다 | 26,700장, 약 57 GiB다(추정) |
| C. 샘플링할 프레임만 추출한다. 합친 데이터셋의 이미지 루트에 링크를 둔다 | 3,382장, 7.2 GiB다. 원본의 `file_name` 규칙이 그대로다 | K가 바뀌면 다시 추출한다. 데이터셋마다 루트가 다르다 |
| D. 추출 폴더 링크를 `data/raw/`에 둔다 | YAML 루트가 `/app/data/raw`로 같다 | 원본 링크 폴더에 가공 결과가 섞인다 |
| E. 학습 중에 MP4를 디코딩한다 | 추출 파일이 없다 | LibreYOLO 내부 Dataset을 바꿔야 한다 |

- B의 용량은 추출 프레임 평균 크기(약 2.3 MB)로 계산했다.

## 결정

- 선택지 C를 구현했다. 링크 구조는 사용자 검토 전이다.
  원본을 바꾸지 않고 목표 100,000장을 채울 수 있다.
- `frames_per_video`를 38로 두면 89개 영상에서 3,382장을 추출한다.
  기존 96,897장에 더하면 100,279장이다.
- 추출 위치는 `data/processed/aihub110-frames/`다.
  - 경로는 `<행동>/<영상>/<영상>_<XML 번호>.jpg`다.
  - 파일 이름은 XML 이름과 같은 규칙이다.
- 추출은 `scripts/data/extract_child_frames.py`가 한다.
  분할 안의 `child_zone`에서 K와 폴더 이름을 읽는다.
- 여러 출처를 합친 데이터셋은 `data/processed/<이름>/images/`를 루트로 쓴다.
  - 루트에는 폴더 링크만 둔다.
  - 링크는 101 원본, 110 원본, 추출 폴더를 가리킨다.
  - 원본 이미지의 `file_name`은 지금처럼 데이터셋 폴더 이름으로 시작한다.
  - 추출 프레임의 `file_name`은 `aihub110-frames/`로 시작한다.
  - YAML의 `train`, `val`, `test`는 이 루트를 가리킨다.
- `person`, `person-mini`, `aihub101-ped*`는 바꾸지 않는다.
  계속 `/app/data/raw`를 루트로 쓴다.
- 프레임 복구와 K=38은 사용자가 정했다(2026-12-07).

## 결과

- 얻는 것: 110 영상 89개를 복구한다. `detect-person-all`은 100,279장이다.
- 얻는 것: 원본을 바꾸지 않는다. 원본 이미지는 복사하지 않는다.
- 잃는 것: 추출 프레임 3,382장(7.2 GiB)을 `data/processed/`에 둔다.
- 잃는 것: 추출 프레임은 MP4를 디코딩해 JPG로 다시 저장한 것이다.
  AI Hub가 준 JPG와 같은 파일이 아니다.
- 잃는 것: 데이터셋마다 이미지 루트가 다르다.
  기존 데이터셋은 `/app/data/raw`, 합친 데이터셋은 `images/`다.
- 확인(2026-12-07): `images/`는 DVC로 추적하는 폴더 안에 있다.
  DVC 3.67.1은 폴더 링크를 따라가지 않는다. 원본을 해시하지 않는다.
- 잃는 것: DVC로 복원하면 `images/` 링크가 없다. 링크를 다시 만들어야 한다.
- 위험: 링크가 끊긴 상태에서는 `dvc add`가 실패한다.
- 해야 할 일:
  - K나 110 manifest가 바뀌면 추출 폴더를 다시 만든다.
    폴더가 이미 있으면 스크립트가 멈춘다.
  - DVC로 복원한 뒤 링크를 다시 만드는 방법을 정한다.
    [dvc-tracking 1.1절](../data/dvc-tracking.md#11-폴더-링크-처리-2026-12-07-확인)
  - 추출 폴더는 DVC로 추적한다(2026-12-07 등록).

## 관련

- [ADR-0001](adr-0001-coco-json-labels.md): 대체하지 않는다.
  이 결정은 추출 프레임과 합친 데이터셋에만 적용한다.
- [dataset-split-plan 6절](../../plans/phase_0/data/dataset-split-plan.md#6-ai-hub-110-사용-계획)
- [raw-manifest](../data/raw-manifest.md#2026-12-07-110-재생성-결과)
- [aihub-110-child-zone 7절](../../records/datasets/aihub-110-child-zone.md#7-mp4-프레임-대응)
