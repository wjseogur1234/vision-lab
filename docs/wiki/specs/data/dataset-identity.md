---
type: spec
version: "1.7.2"
tags: [dataset, identity, fingerprint, reproducibility]
phase: [0, 1, 2]
sources:
  - ../scripts/review/validation_rows.py
  - ../scripts/review/fiftyone/training.py
  - ../docker/compose.fiftyone-val.yaml
  - ../scripts/review/fiftyone/validation.py
  - wiki/specs/tracking/mlflow-tracking-spec.md
  - wiki/specs/adr/adr-0013-dataset-release-identity.md
  - ../data/registry/datasets.yaml
  - ../data/registry/run-inputs.csv
  - ../src/data/identity.py
  - ../src/data/catalog.py
  - ../src/utils/dataset_catalog.py
  - ../scripts/review/import_validation.py
  - ../src/data/registry.py
  - ../src/data/release.py
  - ../src/data/execution.py
  - ../src/data/fingerprint.py
  - ../src/tracking/provenance.py
  - ../src/utils/dataset_paths.py
created: 2026-12-24
updated: 2027-01-01
---

# 데이터셋 식별·명명 및 실행 기록 연결 지침

기존 데이터셋은 [등록 목록](../../../../data/registry/datasets.yaml)에서 찾는다.
표준 이름, 이전 이름, 고유 식별자(UID)와 릴리스 키로 조회한다.
[이전 이름 대응표](../../records/datasets/dataset-migration-results.md#1-이전-이름과-현재-폴더)에서 실제 폴더를 확인한다.
신규 데이터셋은 1~5절의 순서로 준비한다.

> [!note] 갱신됨 (2026-12-24)
> 지침 1.3의 명명 형식은 유지한다.
> 1.4부터 전체 가공본 모드의 화면 이름은 실제 폴더에 맞춘다. 이전 이름은 등록 목록에 보존한다.
> val 모드의 이름과 기존 등록본 재사용은 [6.4절](#64-실행-인덱스와-검수-등록)을 따른다.
> 최초 검토 기준은 [b2242be](https://github.com/wjseogur1234/vision-lab/tree/b2242be8912fe7abd335706aeecafd83443e48e3)다.
> 검증된 폴더 이동과 기존 실행 보존은 [ADR-0013](../adr/adr-0013-dataset-release-identity.md)을 따른다.
> [전환 계획](../../plans/phase_2/data/dataset-migration-plan.md)과 [결과](../../records/datasets/dataset-migration-results.md)를 구분한다.

### 기본 평가 이름 읽기

[평가 설정](../../../../configs/detection.yaml)의 기본값은 `multisource-person-long640-filtered-s2-v1`이다.

| 구성 요소 | 이 데이터셋에서 뜻하는 것 |
|---|---|
| `multisource` | AI Hub 101과 110을 함께 사용한다. 실제 출처는 `source_ids`에서 확인한다. |
| `person` | 사람 한 클래스를 검출한다. |
| `long640` | 저장 이미지의 긴 변은 최대 640픽셀이다. 가로세로 비율을 유지하고 작은 이미지는 확대하지 않는다. |
| `filtered` | 학습 영상에 연결된 검증 촬영 묶음을 제외했다. |
| `s2` | 학습과 검증으로 나눈다. 별도 시험 분할은 없다. |
| `v1` | 이 구성의 첫 릴리스다. 기존 보고서에는 혼합 v2로 나온다. |

릴리스 키는 `full/multisource-person/long640-filtered-s2/v1`이다.
[이름 생성기](../../../../src/data/identity.py)는 각 필드로 이름과 키를 만든다.
저장 이미지의 해상도와 모델의 입력 크기 `imgsz`는 별개다.

## 1. 신규 데이터셋을 만들 때

1. 출처와 대상이 같은 데이터셋이 이미 있는지 확인한다.
2. 같은 목적으로 계속 병행할 구성이라면 별도 구성 이름을 정한다.
3. 이미지 목록, 정답 라벨, 실제 분할 배정을 확정한다.
4. 직전 릴리스와 비교해 버전 증가 여부를 결정한다.
5. 검증을 통과한 결과에만 릴리스 이름을 부여하고 복원 정보를 기록한다.

예를 들어 AI Hub 110에서 사람 검출용 이미지 10만 장을 목표로 추출하고 긴 변이 최대 640픽셀이 되도록 축소한 후 검수 결과를 반영한 뒤 장소별로 학습·검증을 나눈 첫 릴리스라면 다음과 같이 쓴다. 여기서 해상도와 분할 방법은 설명용 가정이다.

| 용도 | 예시 |
|---|---|
| 논리적 데이터셋 | `aihub110-person` |
| 구성 | `100k-long640-reviewed-s2-location` |
| 릴리스 키 | `full/aihub110-person/100k-long640-reviewed-s2-location/v1` |
| 저장 경로 | `data/processed/raw/aihub110-person-100k-long640-reviewed-s2-location-v1/` |
| 분할안 | `location-70-30-v1` |
| 개별 분할 | `train`, `val` |
| 생성 작업 | `build-0042` |

**릴리스 키 하나는 확정된 데이터 구성 하나에만 연결한다.** 같은 키로 다른 이미지, 라벨 또는 분할을 배포하지 않는다. 기존 폴더의 이름에서 릴리스 키를 추측하지 않는다.

## 2. 이름을 정하는 규칙

데이터셋을 선택할 때 필요한 특성은 이름에 표시한다. 정확한 수량, 검수 이력, 분할 비율과 시드, 코드 커밋, 생성 작업 ID, 해시는 메타데이터와 실행 기록에 남긴다.

**폴더 이름**은 `{source}-{target}[-{scale}][-{resolution}][-{variant}][-{split}]-v{release}` 순서로 만든다. 대괄호는 선택 항목을 뜻한다. 생략한 항목의 구분자도 뺀다.

| 항목 | 규칙 |
|---|---|
| source · 필수 | 단일 출처는 `aihub110`처럼 표기한다. 통합본은 `multisource`로 쓰고 실제 출처를 모두 기록한다. |
| target · 필수 | 사람 검출은 `person`, 추출 프레임은 `frames`로 구분한다. 작업별 정답이 다르면 `person-segmentation`처럼 대상을 구체화한다. |
| scale | `100k`는 목표 10만 장을 뜻한다. 실제 수량은 따로 기록한다. |
| resolution | 저장 이미지의 긴 변 상한 640은 `long640`, 고정 크기는 `640x640`으로 쓴다. 기존 `640`의 의미는 생성 설정에서 확인한다. 학습 시에만 적용하는 크기는 생략한다. |
| variant | 선택에 가장 중요한 특성 하나만 쓴다. 대표값은 `original`, `reviewed`, `filtered`, `dedup`, `balanced`, `synthetic`, `augmented`, `merged`, `mini`다. |
| split | 학습·검증은 `s2`, 학습·검증·테스트는 `s3`다. 병행하는 정책을 구분하려면 `s2-random`, `s2-video`, `s2-location`, `s2-camera`, `s2-time`처럼 방법을 덧붙인다. |
| release · 필수 | 동일 프로필·ID·구성 안에서 `v1`부터 양의 정수로 증가시킨다. 삭제한 번호는 재사용하지 않는다. |

### 2.1. 폴더 이름과 릴리스 키 생성

- 프로필은 정식 실험용 `full`과 동작 확인용 `smoke`로 구분한다. `full`은 `data/processed/raw/`, `smoke`는 `data/processed/smoke/`를 쓴다.
- `dataset_id`는 source와 target을, `configuration`은 비어 있지 않은 scale·resolution·variant·split을 정해진 순서대로 하이픈으로 연결한다.
- 선택 항목이 모두 비면 키에서만 `default`를 쓴다. 예를 들어 `full/aihub101-person/default/v1`의 폴더 이름은 `aihub101-person-v1`이다.
- 릴리스 키는 `{profile}/{dataset_id}/{configuration}/v{release}`다. 생성기는 구조화된 필드로 키와 폴더 이름을 만들고 저장된 값과 대조한다. 하이픈을 기준으로 기존 이름을 역추론하지 않는다.
- 영문 소문자·숫자와 단일 하이픈만 허용한다. ID와 구성의 패턴은 `^[a-z0-9]+(-[a-z0-9]+)*$`이다. 경로 충돌 시 생성을 중단한다.
- 분할 표기를 생략하면 이름만으로 분할을 판단할 수 없다. 분할이 확정된 신규 학습용 구성에는 s2 또는 s3를 명시한다. 별도 분할안 ID와 실제 배정표는 계속 보존한다.
- `reviewed`는 검수 결과를 반영한 별도 배포본에만 사용한다. 검수 진행 상태나 전체 처리 순서, `latest`, `final`, 담당자·모델 이름은 붙이지 않는다.
- 각 생성 시도에는 릴리스와 독립적인 고유 작업 ID를 발급한다. 예를 들어 `build-0042`를 실행 기록에 남긴다.

[크기 변환 코드](../../../../src/data/resize.py)의 `target_size`는 축척을 `min(1, max_side / max(width, height))`로 정한다. 320×240은 상한 640에서도 그대로다. 기존 이름만으로 long640을 부여하지 않는다. 생성 설정·코드와 실제 크기를 대조한다.

### 2.2. 같은 출처에서 여러 구성을 병행하는 예시

| 폴더 이름 | 선택 기준 |
|---|---|
| `aihub110-person-100k-long640-v1` | 분할 전 기본 구성 |
| `aihub110-person-100k-long640-s2-v1` | 학습·검증 2분할 |
| `aihub110-person-100k-long640-s2-v2` | 같은 2분할 구성에서 라벨 오류 수정 |
| `aihub110-person-100k-long640-reviewed-v1` | 검수 결과를 반영한 분할 전 구성 |
| `aihub110-person-100k-long640-reviewed-s2-v1` | 검수 결과를 반영한 2분할 |
| `aihub110-person-100k-long640-reviewed-s2-location-v1` | 검수 결과를 반영한 장소 기반 2분할 |

같은 구성 안에서 버전만 달라질 때는 릴리스 목록에 이전 키와 변경 사유를 한 줄로 기록한다. 위 사례는 명명 예시이며 기존 폴더의 실제 변경 이력을 의미하지 않는다.

### 2.3. 기존 경로와 생성기 호환 계약

- [경로 해석기](../../../../src/utils/dataset_paths.py)의 `dataset_path`는 단일 폴더명을 받는다.
  프로필을 생략하면 독립된 `mini` 토큰이 있는 이름은 `smoke`로 해석한다.
- [등록 목록 조회](../../../../src/data/registry.py)에서 키와 UID를 실제 폴더에 연결한다.
  검증된 후보가 하나여야 한다. 따로 지정한 경로와 다르면 중단한다.
- `recorded_path`는 과거 상대 경로와 `/app` 경로, 로컬 `file:` 주소를 해석한다.
  `dataset.previous_path`에는 현재 루트와 이전 이름을 기록한다.
  외부 도구에 전달할 경로는 [실행 조회](../../../../README.md#데이터셋과-과거-실행-찾기)의 `current_path`다.
- [COCO 생성](../../../../src/workflows/preparation.py)에서 `name`을 생략하면 표준 이름을 만든다.
  이미 등록된 이름, 폴더, 학습 YAML이나 포인터와 충돌하면 발급을 중단한다.
  이전 `name=` 방식의 자동 생성 번호는 릴리스에 사용하지 않는다.

## 3. 변경 판단표

| 변경 사항 | 처리 |
|---|---|
| 동일한 입력과 설정으로 재생성해 결과가 동일함 | 생성 작업 ID만 추가한다. |
| 같은 구성에서 이미지 추가·제외 또는 교체 | 릴리스를 올리고 분할 배정을 다시 검증한다. |
| 박스 하나라도 수정하거나 클래스 매핑 변경 | 라벨 버전과 릴리스를 올린다. 대상의 의미 자체가 달라지면 새 ID를 만든다. |
| 동일 정책에서 실제 train/val 배정이 바뀜 | 분할안 버전과 릴리스를 올린다. |
| 기존 장소 분할과 영상 분할을 지속적으로 병행 | 분할 표기를 `s2-location`, `s2-video`로 구분하고 각각 v1부터 관리한다. |
| 원본 크기와 긴 변 상한 640 이미지를 병행 | 별도 구성으로 각각 v1부터 관리한다. |
| 기존 구성과 검수 반영본을 병행 | `reviewed` 구성으로 v1부터 시작한다. |
| 2분할과 3분할을 병행 | `s2`와 `s3`를 독립적으로 관리한다. |
| 검수 상태 또는 문서 오탈자만 변경 | 검수 이력 또는 Git 기록만 남긴다. |
| 모델·학습 증강·학습 입력 크기만 변경 | 학습 실행만 구분한다. |
| 같은 데이터를 다른 경로로 이동 | 키를 유지하고 경로 매핑과 복원 정보를 갱신한다. |

하나의 배포에서 여러 항목이 바뀌어도 릴리스는 한 번만 올린다. 생성 실패나 경로 충돌을 이유로 릴리스 번호를 자동 증가시키지 않는다. 확정 전 작업물은 `data/interim/`에 둔다.

## 4. 파일별 책임과 예시

| 파일 | 기록할 내용 |
|---|---|
| `metadata.yaml` | 기존 생성 이름, 출처, 분할 파일, 이미지 루트와 요약 통계 |
| `release.yaml` | 표준 방식으로 새로 생성한 데이터의 식별 필드, 생성 작업 ID, 부모, 처리 조건, 지문 |
| `manifest.csv` | 가공본의 이미지당 한 행. `file_name`, `split`과 원본 참조를 읽는다. [생성 방식](#가공본별-샘플-식별)마다 열이 다르다 |
| `manifest.csv`의 `split` | 실제 분할 배정. 아래 논리 스키마의 `split.csv` 역할을 한다. |
| `annotations/{train,val,test}.json` | 존재하는 분할별 COCO 정답. 같은 분할의 `file_name`으로 COCO 이미지 ID와 샘플을 연결한다 |
| `configs/prep/splits/` | 분할 생성 방법, 그룹 기준, 목표 비율, 시드 등 입력 설정 |
| [릴리스 목록](../../../../data/registry/datasets.yaml) | 키, 실제 경로, 데이터 포인터가 들어 있는 Git 커밋, DVC 포인터 경로, 전체 해시, 기존 이름, 이전 키, 변경 사유 |

### 가공본별 샘플 식별

[릴리스 목록](../../../../data/registry/datasets.yaml)에서 `frame_manifest`를 먼저 확인한다.
이 값이 없으면 해당 가공본의 `manifest.csv` 첫 행을 읽는다.

| 구분 | 식별자와 해시를 확인하는 방법 |
|---|---|
| [신규 표준 발급](../../../../src/data/release.py) | 발급 시 `sample_id`와 `image_sha256`을 추가한다 |
| [기존 COCO 가공본](../../../../src/data/fingerprint.py) | `sample_id`가 없으면 정지 이미지는 `file_name`, 추출 프레임은 `<source>:<source_clip>#<mp4_index>`로 식별한다. 이미지 파일을 읽어 SHA-256을 계산한다 |
| 분할 전 프레임 폴더 | `frame_manifest`가 가리키는 외부 목록에서 `media_type=video_frame`만 읽는다. `file_name`에서 `frame_prefix`를 떼면 프레임 폴더 안의 상대 경로가 된다 |

2027-01-01 기준 등록본 13개 중 11개는 기존 COCO 가공본이다.
평가 실험 `eval_mix-f1`과 `eval_110-f1`의 입력도 이 형식이다.
기존 파일에 두 열을 추가하면 등록된 목록 해시가 달라진다.
[지문 계산](#콘텐츠-확인과-복원)에는 등록 당시의 파일을 쓴다.

나머지 2개는 아래 목록을 참조한다. 각 경로는 `data/processed/raw/` 기준이다.

| 프레임 폴더 | 참조하는 목록 |
|---|---|
| `aihub110-frames-v1/` | `detect-person-all/manifest.csv` |
| `aihub110-frames-filtered-v1/` | `detect-person-110-100k/manifest.csv` |

### metadata.yaml 작성 예시

아래 YAML은 설계 당시의 논리 예시다.
기존 `metadata.yaml`은 그대로 보존한다.
[신규 생성기](../../../../src/data/release.py)는 `release.yaml`을 별도로 쓴다.
실제 구성 필드는 `identity`에 둔다.
`dataset_id`, `configuration`, `canonical_name`, `release_key`는 최상위 필드다.
복원 검증과 등록은 생성 이후에 진행한다.

| 기존 최상위 필드 | 현행 사용처와 보존 규칙 |
|---|---|
| `name` | tracking/provenance.py와 workflows/detection.py는 이 값이 없으면 폴더명을 사용한다. 과거 name은 그대로 두고 canonical_name을 별도 기록한다. |
| `dataset_folder` | provenance.collect의 출처 추적에 사용한다. 기존 문자열 또는 목록을 유지하고 source_ids를 추가 대조한다. |
| `splits_file` | 기존 분할 파일 해시의 입력이다. 새 split.csv 경로로 임의 교체하지 않는다. |
| `image_root` | data/dataset_input.py의 resolve_image_root가 참조한다. 호스트와 컨테이너에서 같은 이미지 바이트가 읽혀야 한다. |

예시의 `null`은 확정 전에 계산할 값이다. 최초 원본 릴리스의 `parents`는 비어 있을 수 있다.

```yaml
schema_version: 1
identity:
  profile: full
  source: aihub110
  target: person
  dataset_id: aihub110-person
  scale: 100k
  resolution: long640
  variant: reviewed
  split_tag: s2-location
  configuration: 100k-long640-reviewed-s2-location
  release: 1
source_ids: ["aihub:110"]
task: object-detection
classes: [person]
parents: []
selection:
  manifest: manifest.csv
  target_samples: 100000
  actual_samples: null
processing:
  resize: {mode: max-side, pixels: 640, upscale: false}
  pipeline_commit: null
annotations:
  format: coco
  version: 1
split:
  id: location-70-30-v1
  assignment: split.csv
  group_by: location_id
  target_ratios: {train: 0.7, val: 0.3}
  actual_counts: {train: null, val: null}
fingerprints:
  scheme: vision-lab-v1
  algorithm: sha256
  images: null
  annotations: null
  splits: null
  dataset: null
```

### 샘플과 분할

원본 영상의 안정적인 ID와 프레임 번호를 조합해 추출 프레임을 식별한다. 파일 순번, 현지 절대 경로, COCO 내보내기 순서는 사용하지 않는다. 리사이즈해도 같은 원본 프레임의 sample_id는 유지한다. 한 원본에서 여러 크롭이 나오면 각 크롭에 고유 ID를 주고 parent_sample_id를 남긴다.

```csv
sample_id,split
aihub110-video003-frame000121,train
aihub110-video003-frame000122,train
aihub110-video008-frame000021,val
```

분할안 ID는 데이터셋 ID와 구성 범위 안에서 관리한다. 같은 분할안 ID가 다른 배정표를 가리키지 않도록 한다. 시드와 비율이 같아도 실제 ID 배정이 다르면 새 버전이다.

## 5. 검증과 재현

### 분할 검증

- 샘플 ID가 고유하고, 사용할 모든 샘플이 정확히 한 분할에 속해야 한다. 제외한 샘플과 사유는 별도 기록한다.
- 배정표의 ID 집합과 각 COCO 파일의 images 목록을 대조한다. 객체가 없는 정상 이미지도 포함한다. 모든 annotation의 image_id와 category_id 참조를 검증한다.
- 분할 간 동일 이미지 해시 중복은 해소 후 확정한다. 연속 프레임과 유사 장면은 원본 그룹과 유사 이미지 검수로 추가 확인한다.
- 새 장소에 대한 성능을 측정하면 location_id, 새 영상에 대한 성능을 측정하면 video_id가 분할 사이에 겹치지 않아야 한다. 그룹 ID가 누락되면 해당 독립성을 검증했다고 기록하지 않는다.
- 목표 7:3과 실제 이미지 수·그룹 수를 함께 보고한다. 그룹을 쪼개 비율을 맞추지 않는다. 모델 선택에 반복 사용한 val은 독립 test로 보고하지 않는다.

### 기존 해시와 신규 식별값의 구분

현행 `src/tracking/provenance.py`의 필드 의미를 유지한다. 동일한 12자리 값이나 unknown끼리 일치해도 데이터 동일성이 증명되지 않는다.

| 현행 값 | 실제 입력 | 신규 정책 |
|---|---|---|
| dataset_hash / dataset_info.version | 유효한 DVC 포인터의 첫 출력 md5 앞 12자리 또는 아래 예외 처리 | 릴리스 번호와 분리한다. 정수 release로 덮어쓰지 않는다. |
| split_hash | metadata.splits_file이 가리키는 파일의 SHA-256 앞 12자리 또는 unknown | 실제 샘플 배정의 전체 해시는 별도 저장한다. |
| dataset_info.annotations | 분할별 COCO 파일 전체 SHA-256 | 평가 입력의 이미지 해시와 클래스 매핑을 추가 확인한다. |
| `fingerprints.dataset` | 이미지·정답·분할의 전체 지문 | `dataset_digest`로 대조한다. |

[호환 해시 계산](dvc-tracking.md#4-학습-기록과의-연결)은 실제 폴더의 포인터를 먼저 읽는다.
포인터가 없는 기존 `-2split` 계열과 검증된 공유 이미지 2분할은 파일 기반 값을 쓴다.
새 이름에서는 `release.yaml` 또는 부모와 이미지 루트, 실제 분할을 확인한다.
손상 포인터와 필수 파일 누락은 다른 계산법으로 대체하지 않는다.
`hash_source`로 출처를 구분한다.
`unknown`이나 짧은 값의 일치만으로 동일성을 판정하지 않는다.

### 콘텐츠 확인과 복원

[지문 계산 코드](../../../../src/data/fingerprint.py)는 전체 지문과 사용 분할의 지문을 구분한다.
`split_digest`는 해당 분할에 같은 규칙을 적용한 결과다.
`input_digest`에는 샘플과 COCO ID의 대응, 클래스와 모델별 클래스 매핑도 들어간다.
부분 추론은 선택된 이미지와 해당 정답만 대조한다.

1. 이미지별 실제 파일 바이트의 SHA-256을 구한다. 심볼릭 링크는 대상을 읽고 대상이 없으면 검증을 중단한다. 외부 원본은 별도 보존 위치와 복원 방법도 기록한다.
2. 이미지 목록은 sample_id와 이미지 해시 쌍, 분할은 sample_id와 split 쌍을 각각 ID 순으로 정렬한다. 라벨은 분할별 COCO 파일의 상대 경로와 원본 파일 해시 쌍을 경로 순으로 정렬한다.
3. 각 목록을 UTF-8 JSON 배열로 직렬화한다. Python 기준 `json.dumps(rows, ensure_ascii=False, separators=(",", ":"))` 결과를 개행 없이 해시한다. 소문자 64자리 16진수로 저장한다.
4. 같은 직렬화 규칙으로 `["vision-lab-v1", images, annotations, splits]`를 해시해 dataset 값을 만든다. 각 변수에는 앞서 구한 해시 문자열을 넣는다. 생성 시각, 빌드 ID, 절대 경로, metadata.yaml 자체는 제외한다.
5. 이 방식은 COCO 파일의 공백이나 순서 변경도 감지한다. 해시가 다르면 원인을 확인한다. 단순 재직렬화라면 기존 확정본을 유지하고 새 바이트를 같은 키에 덮어쓰지 않는다.
6. DVC 추적본은 포인터 커밋 후 등록 목록에 복원 정보를 남긴다.
   현행 등록본은 `data/registry/validation.csv`와 DVC 포인터를 확인한다. 보조 자료와 외부 원본도 준비한다.
   별도 작업 공간에 복원한 뒤 해시를 대조한다.
   [DVC 복구 범위](dvc-tracking.md#이름-변경-후-포인터-찾기)를 확인한다.

### 실험과 도구 연결

| 도구 | 적용 기준 |
|---|---|
| Hydra | 릴리스 키를 경로로 해석하고 metadata.yaml과 일치하는지 실행 전에 확인한다. |
| DVC·Git | 실제 데이터와 포인터 이력을 보존한다. 외부 링크 대상까지 복원되는지 확인한다. |
| FiftyOne | [val 모드](#64-실행-인덱스와-검수-등록)는 UID와 분할로 검증본을 찾는다. [전체 가공본 모드](../evaluation/qualitative-evaluation.md#전체-가공본-모드의-등록-기준)는 폴더명과 이전 등록 이력을 쓴다. 검수 결과를 학습에 반영할 때는 ID 목록과 수정 라벨을 확정한다. |
| MLflow | [실험명](../tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)은 작업과 데이터셋 약칭으로 정한다. 각 입력의 릴리스 키, 전체 해시, 분할안 ID, 사용 분할과 복원 참조를 기록한다. |

학습과 평가 데이터가 다르면 `train_data.release_key`와 `eval_data.release_key`처럼 구분한다. 모델 비교 시 평가에 사용한 이미지·정답·분할의 해시와 평가 설정을 대조한다. 전체 해시가 다르더라도 평가 부분만 동일할 수 있으므로 평가용 부분 해시를 별도로 기록한다. 평가 입력이나 지표 설정이 다르면 동일 조건 순위표에서 분리한다.

## 6. 기존 이름과 실행 기록의 호환성

> [!note] 갱신됨
> 2026-12-30에 가공 폴더를 `full`에서 `raw`로 옮겼다.
> 이전 기록의 백업을 확보한 뒤 MLflow와 실행 입력 색인의 경로도 바꿨다.
> 실행 ID, 릴리스 키, 평가 지표와 원본 데이터 지문은 유지했다.

**이전 기록은 변경 전 백업에 보존한다.** 새 이름으로 검색할 수 있도록 별도 매핑을 추가한다. 논리적 이름을 전환한 뒤에도 기존 경로를 유지할 수 있다. 이름 변경만으로 재학습하거나 과거 평가값을 다시 계산하지 않는다.

### 6.1. 원본 보존 범위

| 대상 | 보존할 정보 | 신규 연결 방식 |
|---|---|---|
| 학습 | 원본 Run ID, 실행 명령, Hydra 확정 설정, 코드 커밋, 로그와 지표, 가중치·옵티마이저 등 저장된 체크포인트 상태 | 학습 입력과 학습 중 검증 입력을 각각 기록한다. |
| 평가 | 평가 Run ID, 원본 예측, COCO 정답 참조, 평가 설정, 지표와 보고서 | 실제 평가한 체크포인트의 해시와 출처 학습 Run ID를 연결한다. 외부 가중치는 출처를 별도 기록한다. |
| MLflow | 실험·실행 ID, 파라미터, 지표 값, 입력 지문과 아티팩트 | [실험 분류와 입력 경로](../tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)를 실제 폴더와 맞춘다. 이전 이름과 경로는 별도 태그와 외부 색인에서 조회한다. |
| Git·DVC | 과거 커밋, 설정과 포인터, 복원에 필요한 데이터 객체 및 외부 이미지 | 과거 버전의 복원 시험 전에는 관련 객체를 정리하지 않는다. |
| FiftyOne | 기존 등록 ID와 이름, 샘플 ID, 라벨, 검수 기록, 예측, 평가 키와 저장된 View | 기존 등록본을 UID에 연결한다. 이름 전환을 위해 삭제 후 재등록하지 않는다. |

### 6.2. 릴리스 목록과 별칭

[등록 목록](../../../../data/registry/datasets.yaml)의 `releases`에서 발급한 키를 찾는다.
`holds`는 충돌 사유를 보존한다.
아래는 기본 학습 데이터의 등록 필드 일부다.

```yaml
uid: ds-f82f34731ebd897e8a1697e9890e2d41
status: verified
profile: full
aliases: [aihub101-ped-2split, person-2split]
path: data/processed/raw/aihub101-person-s2-location-v1
release_key: full/aihub101-person/s2-location/v1
canonical_name: aihub101-person-s2-location-v1
```

통합한 사본의 이전 포인터와 검수 등록은 `alias_history`에서 찾는다.
[101 사본 통합](dvc-tracking.md#101-사본-통합)을 참조한다.

- UID는 확정한 데이터 스냅샷 한 건을 식별한다. 데이터셋 계열 ID와 분리하고 재사용하지 않는다. 이름·경로만 바꾸면 유지하고 실제 구성이 변경되면 새 릴리스와 UID를 만든다.
- 2절의 명명 규칙에 따라 표준 이름과 키를 생성한다. 별칭은 과거 입력을 찾는 용도다. 같은 프로필에서 한 이름이 여러 스냅샷을 가리키면 당시 커밋·포인터·해시로 구분한다. 최신 버전으로 자동 대체하지 않는다.
- 실행 시 프로필과 UID 또는 키를 우선 사용한다. 별칭만 제공되면 후보가 하나이며 검증된 경우에만 자동 연결한다. 여러 참조가 서로 다르면 중단하고 충돌을 보고한다.

| 등록 상태 | 판단 근거 | 후속 조치 |
|---|---|---|
| `verified` | 입력을 복원하고 대조했다 | 실행별 입력도 [6.3절](#63-실행별-입력-색인)에서 확인한다 |
| `unverified` | 같은 입력임을 입증할 자료가 부족하다 | 당시 포인터와 해시를 확보한다 |
| `conflict` | 참조 충돌, 해시 불일치 또는 분할 간 이미지 중복이 있다 | [등록 목록](../../../../data/registry/datasets.yaml)의 `reason`을 확인한다 |

미확정 입력은 과거 기록 조회에만 쓴다.
신규 키로 자동 재개하거나 동일 조건 비교에 합치지 않는다.
분할 간 이미지가 겹치면 당시 배정을 보존한다.
중복을 제거한 구성은 별도 릴리스로 등록한다.

### 6.3. 실행별 입력 색인

[실행 입력 색인](../../../../data/registry/run-inputs.csv)은 입력 하나당 한 행이다.
저장소와 실행 ID, 역할, 시도 번호와 분할을 함께 구분한다.
같은 실행의 기존 로그를 수정하지 않고 원본 위치를 참조한다.
[조회 명령](../../../../README.md#데이터셋과-과거-실행-찾기)은 실행 ID와 이전 이름도 받는다.

| 필드 | 기록 기준 |
|---|---|
| `tracking_store`, `run_id`, `role` | 저장소 식별자, 실제 실행 ID, `train`·`validation`·`evaluation` 중 하나. 화면 표시명만으로 매칭하지 않는다. |
| `original_ref`, `uid`, `release_key`, `split` | 당시 이름 또는 경로와 검증한 입력 참조. 확인하지 못한 값은 비워 둔다. |
| `split_digest`, `config_ref`, `status` | 실행에 실제 사용한 부분의 해시, 확정 설정 참조, 이 실행과 데이터의 연결 상태 |
| `source_train_run_id`, `checkpoint_digest`, `eval_protocol_ref` | 평가한 모델의 출처, 실제 가중치 파일 해시, 평가 조건 기록 위치 |

릴리스 검증과 과거 실행의 연결 검증은 따로 관리한다. 현재 폴더가 검증되었더라도 과거 Run이 그 시점에 동일 데이터를 사용했다는 증거가 없으면 해당 행은 `unverified`로 남긴다.

### 6.4. 실행 인덱스와 검수 등록

[카탈로그 생성기](../../../../src/data/catalog.py)는 `data/processed/catalog/`에 다음 파일을 만든다.

| 파일 | 확인할 내용 |
|---|---|
| `README.md` | MLflow 실험과 검수본 대응표, 원천별 폴더와 실행 목록 |
| `lineage.md` | 원천별 파생 관계, 프레임 입력과 이미지 공유 경로 |
| `datasets.csv` | UID, 상태, 분할, 이미지·메타데이터 경로, 검수 이름과 실행 수 |
| `aliases.csv` | 이전 이름과 현재 경로 |
| `experiments.csv` | 실행별 입력 경로, 학습과 두 비교 입력의 Run ID, MLflow 주소 |

[val 자동 검수](../../../../README.md#val-평가와-비교-자동-연결)는 같은 UID의 `val` 등록본을 찾는다.
[등록 코드](../../../../scripts/review/fiftyone/validation.py)는 릴리스 키, 분할 해시, 정답과 매니페스트를 대조한다.
기록된 메타데이터 해시가 있으면 함께 확인한다.

| 등록 상황 | FiftyOne 화면 이름 |
|---|---|
| 같은 UID의 검증본이 이미 있음 | 기존 이름을 유지한다. MLflow 실험명을 바꿔도 자동으로 개명하지 않는다 |
| 평가로 처음 등록 | MLflow 실험명 전체가 `eval_[a-zA-Z0-9_-]+`와 일치하면 그 이름을 쓴다 |
| 다른 형식의 실험명 또는 비교로 처음 등록 | [데이터셋에서 계산한 기본 평가 실험명](../../../../scripts/review/validation_rows.py)을 쓴다 |

예를 들어 `compare_110-f1`의 비교도 `eval_110-f1` 검증본에서 본다.
모델과 체크포인트는 [저장 뷰](../evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)로 구분한다.

[생성기](../../../../src/utils/dataset_catalog.py)는 `outputs/fiftyone/val/validation.json`을 읽는다.
등록 정보와 건수가 일치하는 검증본만 연결한다.
카탈로그에는 해당 실행의 실제 저장 뷰 이름을 표시한다.
[수동 검수](../../../../README.md#검증본만-수동으로-연결)는 `outputs/fiftyone/manual/validation.json`을 쓴다.
이 모드에서는 모델별 검색어를 표시하지 않는다.
자동 검수에서 수동 모드로 돌아갈 때는 [목록만 갱신](../../../../README.md#기존-검증본을-수동-모드로-열기)한다.

레지스트리의 `parent_ref`와 별칭을 먼저 확인한다.
미등록 폴더는 `release.yaml`과 `metadata.yaml`에서 관계를 찾는다.
검증된 실행은 UID와 릴리스 키를 대조한다.
보류한 혼합본은 별도로 표시한다. 다른 입력과 충돌하면 연결을 보류한다.
[가공 데이터 경로](../../../../README.md#가공-데이터-경로)에서 갱신 방법을 확인한다.

- [실행 색인 복원](../tracking/ssot-spec.md#4-색인과-보고서-재생성)은 MLflow 서버가 필요하다. 작업 링크와 보고서를 갱신하므로 읽기 전용 조사에서는 기존 색인을 확인한다.
- `src/tracking/run_index.py`와 `dataset_reports.py`에서 원본 dataset, dataset_hash, split_hash, annotation_sha256 및 체크포인트 참조를 보존한다. 기존 보고서의 분할·데이터 해시별 그룹은 유지하고 새 UID 기준 검색은 별도 색인으로 제공한다. 전후 Run 누락, 중복, 링크 단절을 검사한다.
- `scripts/review/fiftyone/training.py`는 /dataset의 val 해시로 VERSIONS를 조회한다. REVIEWED 분기는 v2 검증 분할을 요구하며 v3 접미사를 사용한다. 이 v3를 새 release 3으로 간주하지 않는다. 기존 검증 분할 조건을 유지한다.
- EVAL_DATASET, DATASET_NAME, 물리 경로와 실제 등록 ID를 각각 기록한다. catalog.py의 watch_catalog는 폴더명과 파일 수정 시각에 의존한다. CURATED 예외와 browse-full- 이름 변경 경로가 있으므로 원본 DB에서 자동 등록을 돌려 매핑을 시험하지 않는다. 복제 DB에서 results.py의 import_results까지 실행해 View, 평가 키, 예측과 검수 필드가 유지되는지 확인한다.

## 7. 학습 재개와 평가 비교 기준

### 7.1. 학습 재개

현행 `src/train/pipeline.py`는 run_new와 run_resume을 구분하고 _attempt_provenance에서 provenance.collect를 호출한다. run_resume은 resume.prepare를 거쳐 기존 세션에 시도를 추가한다. 따라서 별도 출력 폴더만으로 원본 기록이 보호되지 않는다.

호환성 시험에서는 실행 폴더·설정·체크포인트와 추적 저장소를 격리한 복제본을 사용한다. 원본 MLflow URI에 쓰지 않는지 확인하고 기존 Run ID 조회가 복제본에서 성공해야 한다. 원본 설정의 경로를 복구하거나 기존 경로 해석기를 이용한다. 재개 명령이 임의의 데이터셋 변경을 지원한다고 가정하지 않는다. 당시 학습·검증 입력, 분할, 클래스 매핑, 모델 설정 및 필요한 체크포인트 상태를 대조한다. 복제본에서 추가된 재개 시도와 원본 Run의 대응, 시작 체크포인트 해시 및 epoch·step을 기록한다. 가중치만 남아 있으면 새 학습의 초기값으로 사용했다고 표시한다.

### 7.2. 평가 비교

현행 `src/workflows/detection.py`의 _check_full_split은 전체 평가에 부족한 부분 추론을 거부한다. 이 검사를 유지한다. `src/eval/comparison.py`의 check_comparable과 _validate_input은 이름 외에도 버전·분할 해시, 정답 및 가중치, 해당 시 DVC 정보 등을 검증한다. 아래 표에서 별도 비교는 독립 검증을 전제로 한 정책이다.

- [비교 코드](../../../../src/eval/comparison.py)는 등록된 별칭을 UID로 대조한다.
  저장된 `metrics.json`과 원래 실행 정보는 수정하지 않는다.
  각 실행의 입력 지문 또는 검증된 과거 색인을 확인한다.
- 학습 데이터 변경으로 전체 버전이 달라지면 기존 비교기가 거부할 수 있다. 독립된 평가 입력 검증 경로가 구현되기 전에는 기존 제한을 유지한다. 이후에도 각 Run은 자신의 원본 스냅샷으로 먼저 검증한다.

5절의 해시 규칙을 각 평가 입력에도 적용한다. 실제 사용한 샘플 목록과 이미지 바이트, 해당 정답과 클래스 매핑, 분할 배정을 포함한다. 필터링한 평가라면 실제 부분집합 기준으로 계산한다. 전처리·후처리, 점수 및 IoU 기준, 최대 검출 수, 지표 정의와 평가 코드 버전은 별도 평가 조건으로 고정한다.

| 확인 결과 | 처리 |
|---|---|
| 경로·이름만 변경되고 입력과 조건이 동일 | 기존 결과를 유지하고 새 이름으로 조회한다. |
| 학습 데이터만 변경되고 평가 입력과 조건은 동일 | 독립 검증을 통과한 경우에만 별도 비교한다. 학습 데이터 차이와 평가 샘플 누수 검사 결과를 함께 표시한다. |
| 평가 이미지·라벨·클래스 매핑·평가 조건이 변경 | 과거 결과를 별도 그룹으로 보존한다. 직접 비교가 필요하면 대상 모델을 공통 조건으로 새로 평가한다. |
| 과거 입력이나 모델을 확인할 수 없음 | 확인 가능한 지표는 보존하고 동일 조건 순위표에서는 제외한다. |

재평가 시 새 Run ID와 보고서를 생성하고 원본 평가 ID를 참조한다. 같은 모델을 재현하는 시험에서는 체크포인트 해시도 같아야 한다. 서로 다른 모델을 비교할 때는 모델별 해시를 기록하고 공통 평가 조건을 맞춘다.

## 8. 단계별 전환과 복구

최초 조사 대상은 전체 19개와 확인용 표본 6개였다.
아래 항목은 당시의 검증 기준이다.
[시점별 집계](../../records/datasets/dataset-migration-results.md#3-조사-시점별-집계)에서 후속 정리를 확인한다.

| 기존 이름 | 확인할 내용 |
|---|---|
| `detect-person-110-100k-640-2split-v3` | v3가 생성 순번인지, 실제 배정표와 이미지 크기가 무엇인지 확인한다. |
| `detect-person-110-100k-640-review-v1-2split` | 검수로 라벨·제외 목록·배정 중 무엇이 바뀌었는지 비교한다. |
| `person`, `detect-person-all` | 출처 구성과 클래스 매핑이 같아야 동일 계열로 분류할 수 있다. |
| `person-mini` | smoke 프로필과 부모 샘플 목록을 확인한다. |

1. **현황과 복구 기준을 기록한다.** 경로, 심볼릭 링크, Hydra 설정, DVC 포인터, 실행별 참조와 FiftyOne 등록을 대조한다. Git 기준 커밋과 MLflow·FiftyOne의 DB 및 관련 파일 백업을 확보하고 복구 가능 여부를 확인한다.
2. **대표 사례를 검증한다.** 과거 학습과 평가가 모두 있는 한 건을 선택한다. 당시 커밋과 포인터로 별도 공간에 복원하고 현행 후보의 샘플·이미지·라벨·분할을 대조한다. 기존 v3를 새 릴리스 3으로 자동 변환하지 않는다.
3. **별칭을 먼저 연결한다.** 원본 경로를 그대로 둔 채 신규 키와 과거 이름을 연결한다. Hydra 입력 선택, 학습 재개, 평가, 모델 비교, Run 색인, FiftyOne 조회에서 동일한 해석 규칙을 적용한다.
4. **회귀 시험 후 확대한다.** 기존 이름과 신규 키가 같은 UID와 입력 해시를 반환하는지 확인한다. 격리된 재개 시험, 같은 체크포인트의 평가 시험, 검수 샘플·예측·View 대조를 수행한다. 지표 허용 오차는 시험 전에 정하고 차이의 근거를 기록한다. 미확정 항목을 제외하고 검증한 데이터셋부터 순차 적용한다.
5. **7단계에서는 검증한 폴더만 옮긴다.** 경로를 직접 읽는 과거 코드에는 별칭만으로 호환성이 생기지 않는다. 이동 시 이전 경로의 읽기 전용 연결 또는 과거 작업 공간 복원 절차를 제공한다. 호스트와 Docker 양쪽에서 COCO 경로, 외부 이미지, DVC 복원과 검수 연결을 다시 확인한다.
6. **전환 결과를 남긴다.** 승인한 정책 변경은 ADR에 기록한다. 전환 전후 키·경로, 영향받은 Run, 통과·보류·충돌 건수, 검사 근거와 복구 기준 커밋을 보고한다.

### 중단 및 롤백

해시 불일치, 잘못된 Run 연결, 과거 경로 단절, 허용 오차 초과 또는 검수 이력 누락이 발생하면 해당 범위의 전환을 중단한다. 신규 매핑을 비활성화하고 이전 레지스트리·설정·경로를 복원한다. DB를 변경했다면 전환 이후 쓰기 내역을 보존한 뒤 영향 범위만 복구한다. 기존 이름으로 학습 입력, 평가 보고서와 검수 기록을 다시 조회하고 원인과 재검증 결과를 기록한다.

## 9. 릴리스 및 전환 승인 체크리스트

- [ ] 이름과 키를 필드에서 재생성했으며 해상도·검수 반영 여부·분할 방식이 실제 결과와 일치한다.
- [ ] 키 및 저장 경로가 유일하며 기존 확정본을 덮어쓰지 않는다.
- [ ] 출처, 부모, 전처리 설정, 실제 건수와 변경 사유를 기록했다.
- [ ] 샘플·분할·COCO 참조가 일치하고 그룹 중복 검증을 통과했다.
- [ ] 다른 작업 공간에서 데이터와 외부 이미지 참조를 복원하고 해시를 확인했다.
- [ ] 학습과 평가 실행에서 각각 사용한 데이터와 설정을 조회할 수 있다.
- [ ] smoke 결과가 정식 평가에 섞이지 않으며 기존 검수 이력이 유지된다.

기존 기록을 전환할 때 추가로 확인한다.

- [ ] 기존 이름과 새 키가 같은 입력을 읽고, 충돌하는 별칭은 자동 연결되지 않는다.
- [ ] 원본 Run·체크포인트·평가 보고서가 보존되고 새 색인에서 역추적된다.
- [ ] 재개·평가·검수 시험 결과와 미확정 항목을 구분해 기록했다.
- [ ] 이전 매핑과 경로로 돌아가는 절차를 격리 환경에서 확인했다.

### 브랜치 호환성 회귀 시험

- [ ] 기존 mini, /app, metadata, .dvc 경로와 신규 키의 경로 해석이 일치한다.
- [ ] 포인터 없는 기존 2split과 신규 s2·s2-location에서 같은 입력의 호환 해시가 일치한다. 누락 파일과 손상 포인터는 자동 승인되지 않는다.
- [ ] 같은 이름에 다른 정답을 넣으면 비교가 차단된다. 검증된 별칭은 기존 metrics 해시를 바꾸지 않고 조회된다.
- [ ] 격리된 재개 시험이 원본 Run에 시도를 추가하지 않는다. 인덱스 재생성 후 기존 보고서와 Run이 누락되지 않는다.
- [ ] FiftyOne의 기존 v2 검증 분할과 검수 반영 v3 연결을 복제 DB에서 확인했다. 중복 등록이 없다.

## 10. 설계 근거와 적용 범위

기준 커밋의 [추적 구현](https://github.com/wjseogur1234/vision-lab/blob/b2242be8912fe7abd335706aeecafd83443e48e3/src/tracking/provenance.py), [평가 비교](https://github.com/wjseogur1234/vision-lab/blob/b2242be8912fe7abd335706aeecafd83443e48e3/src/eval/comparison.py), [검수 설정](https://github.com/wjseogur1234/vision-lab/blob/b2242be8912fe7abd335706aeecafd83443e48e3/scripts/review/fiftyone/common.py)을 기준으로 현행 동작을 기술했다.

이름 형식, 버전 증가 기준, 지문 구성은 vision-lab의 프로젝트 규칙이다.
아래 자료는 식별·버전·분할·추적 개념을 정리할 때 참고했다.

- [ADR-0005](../adr/adr-0005-processed-dataset-names.md) · [ADR-0009](../adr/adr-0009-experiment-classification-and-log-separation.md) — 이전 명명 정책과 실험 분류
- [W3C DCAT 3](https://www.w3.org/TR/vocab-dcat-3/) · [PROV-O](https://www.w3.org/TR/prov-o/) — 식별, 버전과 파생 관계
- [OpenML Split](https://docs.openml.org/reference/tasks/split/) · [GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html) — 분할 배정과 그룹 기반 분할
- [DVC 파일](https://doc.dvc.org/user-guide/project-structure/dvc-files) · [DVC 시작 안내](https://doc.dvc.org/start) — 데이터 포인터와 복원
- [FiftyOne Views](https://docs.voxel51.com/user_guide/using_views.html) · [MLflow Dataset Tracking](https://mlflow.org/docs/latest/ml/dataset/) — 검수 뷰와 실험 입력 추적
