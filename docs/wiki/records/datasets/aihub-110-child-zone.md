---
type: record
version: "0.2.0"
tags: [dataset, aihub, cctv, bbox, video]
phase: [0, 2]
sources: ["wiki/specs/data/metadata-schema.md", "wiki/records/experiments/baseline-evaluation-report.md", "wiki/specs/data/raw-manifest.md", "wiki/GLOSSARY.md", "../data/registry/datasets.yaml"]
created: 2026-11-16
updated: 2026-12-24
---

# AI Hub 110 — 어린이 보호구역 내 어린이 도로보행 위험행동 영상 데이터

어린이 보호구역 CCTV의 프레임별 XML에서 `person` 상자를 읽는다.
원본 이미지가 JPG인지 MP4인지에 따라 라벨을 연결하는 방법이 다르다.

| 보유 자료 | 연결 방법 | 연결한 프레임 |
|---|---|---:|
| JPG와 XML | [영상 폴더와 파일 이름](#3-파일-대응)을 대조한다 | 84,600장 |
| XML과 MP4만 있는 영상 | [XML 번호를 MP4 프레임 번호로 변환](#7-mp4-프레임-대응)한다 | 26,700장 |

합계 111,300장은 라벨과 연결한 전체 프레임 수다.
[혼합 학습용 표본](#6-이-프로젝트에서의-쓰임)은 이 중 영상마다 38장을 골랐다.

> [!note] 갱신됨 (2026-12-24)
> [두 추출 폴더](dataset-migration-results.md#1-이전-이름과-현재-폴더)는 표본 선정 방식이 다르다.
> `aihub110-frames-v1`은 MP4 89개에서 38장씩 추출한 3,382장이다.
> `aihub110-frames-filtered-v1`은 110 전용으로 선별한 24,828장이다.
> [등록 목록](../../../../data/registry/datasets.yaml)의 `frames`는 추출한 프레임 수다.
> 원본 JPG와 연결된 프레임은 이 수에 포함되지 않는다.

> [!note] 근거
> 2026-11-20에 `data/raw/`의 파일을 확인했다.

## 1. 위치와 용량

접근 경로는 `data/raw/110.어린이_보호구역_내_어린이_도로보행_위험행동_영상_데이터/01.데이터/`다.
디스크 사용량은 399 GiB다(`du -shL` 기준).

- `1.Training`만 있다. `2.Validation`은 없다.
- CCTV 분류(`1.CCTV`)만 받았다.

## 2. 폴더 구조와 파일 수

`1.Training/` 아래에 라벨과 원천 폴더가 있다.
각 묶음은 `1.CCTV/` 또는 `1.cctv/`를 쓴다.
원천 폴더에는 이미지와 clip이 있다.

| 묶음 | XML | JPG | MP4 |
|---|---:|---:|---:|
| 기본 | 57,602 | 47,400 | 264 |
| `0708_add` | 9,600 | 4,200 | 61 |
| `0915_add` | 63,371 | 63,301 | 479 |
| 합계 | 130,573 | 114,901 | 804 |

추가분 `0915_add` 라벨 폴더에 `.lnk` 35개가 있다.

## 3. 파일 대응

- XML과 JPG는 행동 묶음과 영상 이름 아래에 있다.
- MP4는 `clip/` 아래의 행동 묶음에 있다.
- 대응을 찾을 때 이름의 대소문자 차이를 확인한다.
- 프레임별 대응 수는 [원본 대응표](../../specs/data/raw-manifest.md#2026-11-24-생성-결과)에 있다. JPG 114,901개 중 84,600개가 XML과 연결됐다.

> [!note] 갱신됨 (2026-12-07)
> XML만 있는 영상 89개를 MP4와 연결했다. 26,700행이다.
> `matched`는 111,300행이 됐다. [원본 대응표](../../specs/data/raw-manifest.md#2026-12-07-110-재생성-결과)
> 대응 규칙은 7절에 있다.

> [!note] 갱신됨 (2026-12-20)
> 영상 이름의 `YYYY_MM_DD_HH_MM`은 [촬영 묶음](../../GLOSSARY.md#데이터-분할)을 정할 때 쓴다.
> [현재 추출 규칙](../../specs/data/metadata-schema.md#3-imagescsv)은 110의 시간대와 날씨를 `missing`으로 둔다.
> 파일명 시각만으로 주간·야간을 분류하지 않는다.
> [v2 검증 범위](../experiments/baseline-evaluation-report.md#메타데이터와-배경-오검출)는 혼합 데이터의 110 표본과 110 전용 표본을 구분한다.

## 4. 이전 조사 기록

2026-11-16 조사에서는 아래 대응 후보를 찾았다.

- `driveway_walk`의 라벨과 이미지가 있었다.
- `fall_down`은 1, 2 묶음에서 둘 다 있었다.
- 당시 ZIP 안의 XML은 130,201개였다.
- 현재 경로의 XML은 130,573개다.
- 두 집계의 차이는 372개다. 원인은 확인하지 못했다.
- 이전 ZIP을 지금 읽을 수 없다. 그래서 더 대조할 수 없다.
- 2026-11-24에 현재 경로를 다시 셌다. XML 130,573개, JPG 114,901개, MP4 804개, `.lnk` 35개로 2절과 같다.

## 5. 라벨 XML 형식

Pascal VOC 형식이다. 프레임마다 XML 1개다.

```xml
<annotation>
  <size><width>3840</width><height>2160</height><depth>3</depth></size>
  <object>
    <name>person</name>
    <bndbox><xmin>3131</xmin><ymin>1182</ymin><xmax>3341</xmax><ymax>1640</ymax></bndbox>
  </object>
  <object>
    <name>vehicle</name>
    <bndbox><xmin>0</xmin><ymin>692</ymin><xmax>274</xmax><ymax>1080</ymax></bndbox>
  </object>
</annotation>
```

- 이미지 크기가 라벨에 있다. 확인한 파일은 3840×2160이다.
- 확인한 클래스 이름은 `person`, `vehicle`, `license plate`다. 파일 1개에서 본 것이다. 전체 클래스 목록은 세지 않았다.
- XML의 `<filename>`은 믿을 수 없다. 실제 이름과 다른 값(`..._crosswalking_..._00001.txt`)이 들어 있다. 실제 경로와 파일 이름으로 짝을 맞춘다.

## 6. 이 프로젝트에서의 쓰임

- 원본과 라벨이 연결된 프레임에서 `person` 상자만 쓴다.
- 유효한 사람 상자가 0개인 프레임은 [배경 이미지](../../GLOSSARY.md#검출-대상과-라벨) 후보다.
- 101과 합쳐 학습한다. 검증 때는 출처별로 110의 지표도 집계한다. [분할 계획 6절](../../plans/phase_0/data/dataset-split-plan.md#6-ai-hub-110-사용-계획)
- `detect-person-all`에 영상 371개를 넣었다. 영상마다 38장이다. ([분할 계획 6.2절](../../plans/phase_0/data/dataset-split-plan.md#62-프레임-샘플링))
- 같은 분에 촬영한 A·B 카메라 영상은 한 분할에 둔다. [촬영 묶음](../../GLOSSARY.md#데이터-분할)

관련 데이터셋: [aihub-101-cctv](aihub-101-cctv.md), [aihub-095-accident](aihub-095-accident.md)

## 7. MP4 프레임 대응

> [!note] 근거
> 2026-12-07에 `lab`에서 확인했다.
> 확인 파일은 `.agents/tmp/aihub110-frame-check/`에 있다. 이 폴더는 지워도 된다.

- `fall_down_3`~`fall_down_10`의 영상 91개는 XML만 있다. JPG 폴더가 없다.
- 같은 이름의 MP4가 `원천데이터*/1.(CCTV|cctv)/clip/fall_down_N/` 아래에 있다.
- MP4는 3840×2160, 15 fps, 450프레임이다. 30초다.
- XML은 영상마다 `_00001`~`_00300`의 300개다. 30초에 300개라서 10 Hz다.
- XML 번호는 1부터, MP4 프레임 번호는 0부터 센다.
  XML 한 칸은 MP4의 15 ÷ 10 = 1.5프레임에 해당한다.
  XML 번호 n을 `floor((n-1) × 1.5)`로 변환한다. 소수점 아래는 버린다.

| XML 번호 | 계산 | MP4 프레임 번호 |
|---|---|---:|
| 1 | 0 × 1.5 | 0 |
| 2 | 1 × 1.5 | 1 |
| 163 | 162 × 1.5 | 243 |

확인 방법은 다음과 같다.

1. JPG와 MP4가 모두 있는 영상 5개를 골랐다.
   `driveway_walk_1`, `driveway_walk_6_4`, `driveway_walk_7`, `fall_down_1`, `fall_down_2`에서 1개씩이다.
2. JPG 1,500장을 MP4 프레임과 픽셀로 비교했다. 기준은 평균 절대 오차다.
3. 1,022장은 가장 가까운 MP4 프레임이 위 규칙과 같았다.
4. 1,387장은 규칙 프레임의 오차가 최소 오차와 0.05 안쪽이었다.
5. `fall_down_3`~`fall_down_10`에서 영상 1개씩 골랐다.
   XML 163번의 상자를 MP4 243번에 그렸다. 8개 모두 사람 위치가 맞았다.

> [!question] 규칙과 다른 최근접 프레임
> 정지 장면은 이웃 프레임끼리 거의 같다. 그래서 최근접 프레임이 규칙과 다를 수 있다고 본다.
> 프레임마다 원인을 확인하지는 않았다.

- 영상 `2020_11_09_13_25_fall_down_sun_B_2`는 라벨이 여러 벌이다. 이 영상은 쓰지 않는다. ([원본 대응표](../../specs/data/raw-manifest.md#2026-12-07-110-재생성-결과))
- 추출 방법과 저장 위치: [분할 계획 6.3절](../../plans/phase_0/data/dataset-split-plan.md#63-mp4-프레임-복구), [ADR-0007](../../specs/adr/adr-0007-video-frames-image-root.md)
