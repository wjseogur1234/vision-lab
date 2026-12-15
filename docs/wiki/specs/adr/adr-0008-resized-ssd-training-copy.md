---
type: adr
version: "0.1.4"
status: 승인
superseded_by:
tags: [dataset, resize, ssd, hdd, training-speed]
phase: [0]
sources: ["wiki/specs/adr/adr-0001-coco-json-labels.md", "wiki/specs/adr/adr-0007-video-frames-image-root.md", "wiki/plans/phase_0/data/dataset-split-plan.md", "wiki/specs/training/training-architecture.md"]
created: 2026-12-09
updated: 2026-12-15
---

# ADR-0008 학습용 축소 복사본을 SSD에 둔다

## 상태

승인 (2026-12-07). 사용자 결정이다. ADR은 2026-12-09에 기록했다.

## 맥락

- [ADR-0001](adr-0001-coco-json-labels.md)은 이미지를 복사하지 않는다.
  학습은 `data/raw/` 링크를 따라 HDD 원본을 읽는다.
- 원본은 `/mnt/data1`에 있다. 회전식 HDD(WD80EAAZ 8 TB)다.
- 프로젝트 폴더는 NVMe SSD(WD_BLACK SN850X 2 TB)에 있다.
- `run-001`은 `yolox-s`로 `detect-person-all`(HDD)을 학습했다.
  - 첫 에폭이 6,061초(약 1시간 41분) 걸렸다.
  - GPU 사용률은 평균 4.7%, 중앙값 0%였다. CPU 사용률은 평균 4.2%였다.
  - HDD 사용률은 100%였다. 읽기 속도는 36 MB/s였다.
  - 원본 JPEG 1장은 약 2.9 MB다. 원본 해상도는 1920×1080, 1280×720, 3840×2160이다.
- 학습 입력 크기는 640이다. 원본 해상도는 학습에 쓰이지 않는다.

## 선택지

| 선택지 | 장점 | 단점 |
|---|---|---|
| A. 긴 변을 640으로 줄인 복사본을 SSD에 만든다 | 약 11 GB다. 읽기와 디코딩이 모두 빨라진다 | 새 데이터셋이 생긴다. 640보다 큰 입력은 원본 정보를 쓰지 못한다 |
| B. 원본을 SSD로 복사한다 | 원본 해상도를 유지한다 | 약 290 GB다. 디코딩 시간은 그대로다 |
| C. LibreYOLO `cache`를 쓴다 | 파일을 더 만들지 않는다 | RAM이 부족할 수 있다. 첫 에폭은 그대로 느리다 |
| D. 로더 `workers`를 늘린다 | 설정만 바꾼다 | HDD가 이미 100%라서 효과가 작다 |

## 결정

- 선택지 A를 쓴다. 사용자가 정했다(2026-12-07).
- HDD 원본은 바꾸지 않는다. 읽기만 한다.
- `scripts/data/resize_dataset.py`가 가공 데이터셋 1개를 읽고 축소 복사본을 만든다.
  - 입력: `data/processed/<원본 데이터셋>/`. 이미지는 그 링크를 따라 읽는다.
  - 출력: `data/processed/<새 이름>/`과 `configs/data/<새 이름>.yaml`
  - 긴 변을 `--max-side`(기본 640)로 줄인다. JPEG 품질은 `--quality`(기본 95)다.
  - 박스 좌표, 넓이, 이미지 크기를 같은 비율로 바꾼다.
  - `file_name`은 원본 데이터셋과 같다. 이미지 루트만 바뀐다.
  - `metadata.yaml`에 `resized_from`을 남긴다. 원본 이름, `max_side`, `jpeg_quality`를 적는다.
- 첫 결과는 `detect-person-all-640`이다(2026-12-07).
  - 이미지 100,279장. 모두 640×360이 됐다.
  - 변환에 24분 8초가 걸렸다.
  - DVC로 추적한다. 11,313,392,425바이트, 파일 100,287개다.
- 다른 크기가 필요하면 새 이름으로 다시 만든다. 예: `detect-person-all-1280`.

## 결과

- 얻는 것: 에폭 시간이 줄었다.
  - `run-001`(`yolox-s`, HDD): 첫 에폭 6,061초.
  - `run-002`(`yolox-s`, `detect-person-all-640`): 에폭 중앙값 472초.
  - 이 둘은 에폭 수와 검증 간격이 다르다. 속도 비교로만 쓴다.
- 얻는 것: 학습 중에 HDD를 읽지 않는다.
- 잃는 것: SSD 공간 약 11 GB를 쓴다.
- 잃는 것: 640보다 큰 입력으로 학습하면 확대한 이미지를 쓴다.
  예: RF-DETR l의 기본 입력은 704다.
- 잃는 것: 데이터셋 해시가 원본 데이터셋과 다르다. 실행 기록에는 축소본의 이름과 해시가 남는다.
- 지킬 것: 원본 데이터셋을 다시 만들면 축소본도 다시 만든다.
- 확인할 것: 학습 중 val은 축소본으로 했다. Phase 3 test 평가의 입력은 아직 정하지 않았다.

## 관련

- [ADR-0001](adr-0001-coco-json-labels.md): 대체하지 않는다.
  라벨은 계속 COCO JSON이다. 이 결정은 학습용 축소본에만 적용한다.
- [ADR-0007](adr-0007-video-frames-image-root.md): 축소 입력은 ADR-0007의 합친 데이터셋이다.
- [training-architecture 8절](../training/training-architecture.md#8-데이터-흐름)
- [dataset-split-plan 8절](../../plans/phase_0/data/dataset-split-plan.md#8-mini-검증-결과-2026-11-24)
