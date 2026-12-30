---
type: spec
version: "0.1.6"
tags: [dvc, data-versioning, dataset, weights]
phase: [0, 1, 2]
sources: ["../configs/eval/models.yaml", "wiki/records/libreyolo/libreyolo-models.md", "wiki/specs/training/training-logging-design.md", "wiki/specs/adr/adr-0004-short-run-dataset-names.md", "wiki/specs/adr/adr-0007-video-frames-image-root.md", "wiki/specs/adr/adr-0008-resized-ssd-training-copy.md", "wiki/GLOSSARY.md", "../data/registry/datasets.yaml", "../src/migrations/dataset_identity/restore_check.py", "wiki/records/datasets/dataset-migration-results.md"]
created: 2026-12-05
updated: 2026-12-30
---

# DVC — 가공 데이터와 가중치 추적

Git에는 `.dvc` 포인터를 올린다.
포인터에는 대상의 MD5와 크기가 있다.
실제 파일을 복원하려면 해당 버전이 DVC 캐시에 있어야 한다.
현재 이 프로젝트에는 DVC 원격 저장소가 없다.

## 이름 변경 후 포인터 찾기

[릴리스 목록](../../../../data/registry/datasets.yaml)에서 `dvc_pointer`를 확인한다.
기존 경로는 `original_pointer`에 보관한다.
포인터의 출력 경로만 바뀌면 객체 MD5는 같다.
이동 전 포인터는 Git 이력과 함께 유지한다.
중복 추적을 막기 위해 [.dvcignore](../../../../.dvcignore)에 이전 포인터를 적는다.
포인터 커밋 전에는 `pointer_commit`을 비워 둔다.
이전 포인터의 커밋은 `original_pointer_commit`으로 찾는다.

### 101 사본 통합

| 호환 링크 | 현재 실제 폴더 |
|---|---|
| `person`, `aihub101-ped` | `aihub101-person-s3-location-v1` |
| `person-2split`, `aihub101-ped-2split` | `aihub101-person-s2-location-v1` |

같은 행의 두 이름은 UID와 입력 지문이 같다.
이전 이름별 생성 정보는 `alias_history`에서 찾는다.
이전 `person.dvc` 파일과 Git 이력을 보존한다.
이 포인터는 현행 DVC 탐색에서 제외한다.
이전 객체는 별도 작업 공간에서 복원한다.
현재 호환 링크 위에 옛 폴더를 체크아웃하지 않는다.
`person-2split`은 독립 DVC 포인터가 없었다.
이전 두 학습 YAML은 파일 그대로 유지한다.
각 YAML의 `path`가 호환 링크를 가리킨다.

### 2026-12-30 추가 등록

가공본 7개와 학습 설정 6개를 추가했다.
`aihub110-frames-filtered-v1`은 프레임 24,828개를 담는다.
프레임에는 별도 학습 설정이 없다.
공유 이미지 링크는 등록 목록의 `links`에서 복원한다.
새 실행은 포인터 MD5 앞 12자를 `dataset_hash`로 쓴다.
이전 실행과 비교할 때는 UID와 분할 지문을 확인한다.
이전 이관 계획보다 현행 등록 목록의 포인터를 우선한다.

### 복구 순서

현행 검증은 `outputs/inventory/`를 사용하지 않는다.
[등록 근거](../../../../data/registry/validation.csv)에서 UID와 데이터 지문을 대조한다.
프로젝트 루트의 `backup`은 외부 백업 폴더로 연결되는 심볼릭 링크다.
`.env`의 `BACKUP_DIR`에 링크 대상의 절대 경로를 지정한다.
`lab`은 같은 절대 경로에 이 폴더를 연결한다.
링크 자체와 백업 파일은 Git에서 제외한다.
`raw/` 전환 백업은 `backup/processed-path-backup-20261230/`에 있다.
복원 전에 링크 대상과 백업 시점을 확인한다.

- `original.db`와 `source.db`는 전환 전 MLflow DB 원본과 스냅샷이다.
- `next.db`는 경로를 바꾼 시점의 DB다. 이후 실행은 운영 DB에서 확인한다.
- `before/`와 `after/`에는 경로 변경 전후의 파일이 들어 있다. 전체 MLflow 아티팩트는 운영 저장소에 있다.
- `supplement/`에는 혼합 2분할 폴더 2개와 메타데이터, 혼합 원본 링크, DVC 밖의 학습 YAML 11개가 들어 있다.

데이터를 복원하려면 보조 자료와 외부 원본, 주 DVC 캐시가 필요하다.
이전 `full/` 보조 자료도 [복원 검사](../../../../src/migrations/dataset_identity/restore_check.py)에서 읽을 수 있다.
과거 Git 커밋에 저장한 포인터는 해당 시점의 `full/` 경로로 찾는다.

다음 명령은 `data/interim/` 아래 빈 폴더에서 복원한 뒤 현행 파일과 대조한다.
검증이 끝나면 임시 폴더를 제거한다.

```bash
docker compose run --rm lab python -m src.migrations.dataset_identity.restore_check backup/processed-path-backup-20261230/supplement
```

별도 작업 공간을 직접 복구하려면 다음 순서를 따른다.


1. [등록 목록](../../../../data/registry/datasets.yaml)의 현행 포인터를 별도 작업 공간에 복원한다.
   이전 데이터 포인터는 현재 호환 링크와 충돌한다.
2. `configs/data/*.yaml.dvc`에서 학습 설정을 복원한다.
   등록된 릴리스 13개는 모두 DVC 캐시에서 복원한다.
   보조 자료의 `configs/data/`와 `data/processed/`를 같은 상대 경로에 복사한다. 심볼릭 링크는 그대로 보존한다.
   [보류한 폴더](../../records/datasets/dataset-migration-results.md#2-기존-이름을-유지한-혼합본)와 공유 이미지 원본도 준비한다.
3. 원본 이미지와 [혼합 원본의 링크](#11-폴더-링크-처리-2026-12-07-확인)를 확인한다.
4. 해당 작업 공간에서 다음 명령으로 등록된 링크를 확인한다.

```bash
docker compose run --rm lab python src/migrations/dataset_identity/links.py
docker compose run --rm lab python src/migrations/dataset_identity/links.py --apply
```

첫 명령은 누락되거나 대상 확인이 필요한 링크를 표시한다.
둘째 명령은 누락된 링크를 만들고 기존 이미지 링크가 같은 폴더에 도달하면 경로를 단축한다.
파생본의 `images/`는 중간 파생본을 거치지 않고 이미지 보유 폴더를 직접 가리킨다.
프레임 링크는 COCO에 기록된 이름을 유지하고 실제 프레임 폴더에 연결한다.
외부 원본은 `data/raw/`를 통해 읽는다.
경로가 충돌하거나 대상이 없으면 중단한다.
[복구 및 롤백 절차](../../../../src/migrations/README.md)를 따른다.

| 복원하려는 대상 | 필요한 자료 | 다음 확인 |
|---|---|---|
| [혼합·110 전용 v2](#2분할-v2) | 가공본, 공유 이미지 원본, 학습용 YAML의 포인터와 캐시 | `images/` 링크가 해당 원본에 연결되는지 확인한다 |
| [기존 모델 평가](#2-명령) | 평가 레지스트리에 지정한 가중치 | 학습 모델은 해당 실행의 `run.json`도 확인한다 |
| [중단된 학습 재개](../training/training-logging-design.md#재개-설정-이력) | 기존 실행 폴더와 `weights/last.pt` | 현재 재개용 파일은 50에폭 보존본과 별도로 관리한다 |

> [!note] 근거
> 2026-12-04에 DVC를 도입했다.
> 2026-12-05에 기존 포인터와 `uv.lock`을 확인했다.
> 2026-12-06에 `person-v3` 포인터 두 개를 등록했다.
> 2026-12-07에 `detect-person-all` 관련 포인터 3개를 등록했다.
> 2026-12-10에 `detect-person-all-640` 포인터 2개(`data/processed/`, `configs/data/`)를 확인해 반영했다.

## 1. 추적 대상

전체 데이터와 포인터는 `data/processed/raw/`에 둔다. 작동 확인용 표본은 `data/processed/smoke/`에 둔다.
이전 이름은 `raw/` 안에 호환 링크로 남긴다. 학습 YAML은 `configs/data/`에서 관리한다.
루트 호환 링크는 사용하지 않는다. 데이터셋 내부의 이미지 공유 링크는 유지한다.
가공본의 `metadata.yaml` 및 학습 YAML에서 경로를 고치면 DVC 해시가 달라진다.
이전 실행은 당시 포인터와 해시를 기록하므로 해당 Git 버전과 함께 확인한다.

[`-mini` 표본과 `-640` 해상도 축소본](../../GLOSSARY.md#가공-데이터셋)을 구분한다.
표본은 이미지 수를 줄인다. 해상도 축소본은 모든 이미지를 유지한다.

외부 사전학습 가중치는 프로젝트 루트의 `weights/`에서 관리한다.
배포자가 정한 파일명을 유지한다. `meta.source.sha256`은 파일 전체의 SHA-256이다.
[학습 설정](../../../../configs/train/model/)에서 초기 가중치 경로를 확인한다.
[평가 레지스트리](../../../../configs/eval/models.yaml)의 사전학습 항목에서 같은 파일의 경로와 해시를 확인한다.
[P2 학습](../../records/libreyolo/libreyolo-models.md#yolo9_p2-s-가중치-옮겨-받기)은 YOLO9-S의 외부 원본에서 시작한다.
등록한 사전학습 원본 4개와 이전 사본 4개의 SHA-256을 대조했다. 모델별로 두 값이 일치했다.
파일 크기는 각 포인터의 `outs.size`에서 확인한다. 단위는 바이트다.

| 가중치 포인터 | 대상 |
|---|---|
| [LibreYOLOXs.pt](../../../../weights/LibreYOLOXs.pt.dvc) | `yolox-s` 기준 가중치 |
| [LibreYOLO9s.pt](../../../../weights/LibreYOLO9s.pt.dvc) | `yolo9-s` 기준 가중치. `yolo9_p2-s`가 옮겨 받는다 |
| [LibreDFINEs.pt](../../../../weights/LibreDFINEs.pt.dvc) | `dfine-s` 기준 가중치 |
| [LibreRFDETRs.pt](../../../../weights/LibreRFDETRs.pt.dvc) | `rfdetr-s` 기준 가중치 |

프로젝트에서 학습한 가중치는 `outputs/workspace/detect/<시각>/weights/`에 둔다.
2026-12-20에 학습 실행 6개의 호환 링크를 제거하고 실제 폴더를 이 경로로 옮겼다.
이관 당시 학습 가중치 71개와 외부 원본 4개의 SHA-256이 원본과 일치했다.

> [!note] 갱신됨 (2026-12-20)
> 이후 [P2 초기화 실행](../../records/experiments/baseline-evaluation-report.md#부록-p2-초기화-확인)을 삭제했다.
> 당시 학습 폴더는 5개, 그 안의 `.pt` 파일은 70개였다.
> 이 중 각 모델의 첫 50에폭 최고점과 종료본만 DVC에 등록했다.

실행별 포인터 10개의 `outs`는 그대로 유지했다. `meta.source.preserved_path`는 새 경로를 가리킨다.
`last-epoch-0050.pt`는 2026-12-13에 보존한 50에폭 종료본이다.
모두 51에폭 재개 시 읽은 파일과 해시가 같다.
P2 학습은 `weights/LibreYOLO9s.pt`에서 시작했다.
[0에폭 P2의 이력](../../records/experiments/baseline-evaluation-report.md#v1에서-제외한-p2-가중치-기록)은 평가 보고서에 남겼다.
각 종료본 포인터는 원본 클래스, 학습 설정, 클래스 대응과 검출 헤드 정보를 담는다.
체크포인트의 `epoch=49`는 0부터 센 50번째 에폭이다.
D-FINE의 `class_0`은 학습 데이터의 `person`이다.
RF-DETR은 클래스가 1종이고 분류층 출력 차원은 2다.
종료본에는 옵티마이저 상태와 EMA 가중치가 있다.
포인터의 `meta.source`에 원본 학습 UUID와 경로, 원본 SHA-256, epoch를 적었다.
[평가 레지스트리](../../../../configs/eval/models.yaml)는 `best-epoch-0050.pt`를 사용한다.
`0050`은 선택 구간의 마지막 에폭이다. 실제 최고점은 30에폭 또는 40에폭이다.
최고점 포인터의 `meta.selection`에 선택 기준과 구간을 적었다.
`meta.source.epoch`는 1부터 센 실제 학습 에폭이다.
두 종류의 포인터 모두 `meta.source.preserved_path`에 보관 경로를 적는다.

| 학습 모델 | 최고점 포인터 | 종료본 포인터 | 원본 학습 UUID 앞 8자 |
|---|---|---|---|
| `yolox-s` | [40에폭](../../../../outputs/workspace/detect/2026-12-08-15-11-23-000000/weights/best-epoch-0050.pt.dvc) | [50에폭](../../../../outputs/workspace/detect/2026-12-08-15-11-23-000000/weights/last-epoch-0050.pt.dvc) | `ac01bdb4` |
| `yolo9_p2-s` | [30에폭](../../../../outputs/workspace/detect/2026-12-08-21-29-38-000000/weights/best-epoch-0050.pt.dvc) | [50에폭](../../../../outputs/workspace/detect/2026-12-08-21-29-38-000000/weights/last-epoch-0050.pt.dvc) | `04c4875f` |
| `yolo9-s` | [40에폭](../../../../outputs/workspace/detect/2026-12-09-08-49-21-000000/weights/best-epoch-0050.pt.dvc) | [50에폭](../../../../outputs/workspace/detect/2026-12-09-08-49-21-000000/weights/last-epoch-0050.pt.dvc) | `063b4606` |
| `dfine-s` | [30에폭](../../../../outputs/workspace/detect/2026-12-09-18-50-12-000000/weights/best-epoch-0050.pt.dvc) | [50에폭](../../../../outputs/workspace/detect/2026-12-09-18-50-12-000000/weights/last-epoch-0050.pt.dvc) | `7670b377` |
| `rfdetr-s` | [30에폭](../../../../outputs/workspace/detect/2026-12-10-07-08-43-000000/weights/best-epoch-0050.pt.dvc) | [50에폭](../../../../outputs/workspace/detect/2026-12-10-07-08-43-000000/weights/last-epoch-0050.pt.dvc) | `a36bda31` |

학습 모델 평가에는 해당 실행의 `run.json`도 필요하다.
이 파일과 현재 재개용 `last.pt`는 위 포인터에 포함되지 않는다.
이관한 학습 실행 기록은 로컬 실행 폴더와 MLflow의 `run.json`에서 확인한다.

### 가공 데이터 포인터

아래 표는 전환 전 포인터와 당시에 추적한 크기다.
복구할 때는 [표준 이름](../../records/datasets/dataset-migration-results.md#1-이전-이름과-현재-폴더)의 포인터를 먼저 확인한다.
`person.dvc`와 `aihub101-ped.dvc`는 [101 표준본](../../../../data/processed/raw/aihub101-person-s3-location-v1.dvc)으로 통합했다.
[추출 프레임](../../../../data/processed/raw/aihub110-frames-v1.dvc)과 [110 이미지 원본](../../../../data/processed/raw/aihub110-person-100k-long640-s3-v1.dvc)도 경로가 바뀌었다.

| 이전 포인터 파일 | 대상 | 크기 |
|---|---|---|
| `data/processed/raw/person.dvc` | 기준 데이터셋. 파일 6개 | 99,248,917 B |
| `configs/data/person.yaml.dvc` | 기준 데이터셋 YAML | 289 B |
| `data/processed/raw/aihub101-ped.dvc` | AI Hub 101 가공 데이터. 파일 6개 | 99,248,987 B |
| `configs/data/aihub101-ped.yaml.dvc` | AI Hub 101 데이터셋 YAML | 295 B |
| `data/processed/raw/detect-person-all.dvc` | 101·110 혼합 데이터셋. 파일 8개. `images/` 링크는 빠진다 | 137,893,875 B |
| `configs/data/detect-person-all.yaml.dvc` | 혼합 데이터셋 YAML | 408 B |
| `data/processed/raw/aihub110-frames.dvc` | 110 MP4 추출 프레임. 파일 3,382개 | 7,709,053,236 B (약 7.2 GiB) |
| `data/processed/raw/detect-person-all-640.dvc` | SSD 640 해상도 축소본. 파일 100,287개 ([ADR-0008](../adr/adr-0008-resized-ssd-training-copy.md)) | 11,313,392,437 B (약 10.5 GiB) |
| `configs/data/detect-person-all-640.yaml.dvc` | 640 해상도 축소본 YAML | 428 B |
| [detect-person-110-100k-640.dvc](../../../../data/processed/raw/detect-person-110-100k-640.dvc) | 110 전용 v2가 공유하는 이미지 원본 포함. 파일 100,006개 | 11,685,555,413 B |

- 기존 3분할의 기본 파일 6개는 COCO JSON 3개, `manifest.csv`, `issues.csv`, `metadata.yaml`이다.
- `detect-person-all`은 출처별 test JSON 2개가 더 있어 8개다.
- `detect-person-all-640`은 위 8개에 축소 이미지 100,279장을 더해 100,287개다.

추적 여부 기준은 다음과 같다.

| 구분 | 추적 여부 | 이유 |
|---|---|---|
| 현행 가공본 포인터 15개와 학습 YAML 포인터 17개 | 추적한다 | [2분할 v2](#2분할-v2)와 [110 검수 반영본](#110-학습-라벨-보정-v3)도 포함한다 |
| 외부 원본 4개, 평가용 최고점 5개, 종료본 5개, 연장 후 최고점 3개 | 추적한다 | 원본과 최고점은 비교 평가에 쓴다. 종료본은 연장 직전의 학습 상태다 |
| 원본 이미지(`RAW_DATA_DIR`) | 제외한다 | 읽기 전용 원본이다. 심볼릭 링크로만 연결한다 |
| 표본 데이터셋(`person-mini`, `detect-person-all-mini`) | 제외한다 | 동작 확인용이라 언제든 다시 만든다 |
| 나머지 후보 가중치 2개(`LibreYOLOXm.pt`, `LibreYOLO9t.pt`) | 제외한다 | 없으면 LibreYOLO가 공식 가중치를 자동 내려받는다 |

- 캐시는 복사 방식이다. ext4라 reflink를 쓰지 못한다.
  추출 프레임을 등록하자 `.dvc/cache`가 164 MB에서 7.5 GB로 늘었다.
  `detect-person-all-640`까지 포함하면 캐시 용량이 더 커진다.

### 1.1 폴더 링크 처리 (2026-12-07 확인)

`detect-person-all/images/`에는 원본과 추출 폴더로 가는 폴더 링크가 있다. [ADR-0007](../adr/adr-0007-video-frames-image-root.md)

- DVC 3.67.1은 추적 폴더 안의 폴더 링크를 따라가지 않는다.
- 링크는 해시와 파일 수에 들어가지 않는다. 작업 폴더에는 그대로 남는다.
- 링크 대상 원본은 바뀌지 않는다. inode와 권한이 그대로였다.
- 링크가 끊겨 있으면 `dvc add`가 실패한다(`No such file or directory`).
- `dvc checkout`으로 복원하면 `images/` 링크는 생기지 않는다.
  복원한 뒤에는 링크를 다시 만들어야 한다.
- [링크 도구](../../../../src/migrations/dataset_identity/links.py)는 등록된 경로를 처리한다.
  보류 중인 `detect-person-all`의 내부 링크는 별도로 복원한다.
  [복원 시험 코드](../../../../src/migrations/dataset_identity/restore_check.py)는
  보조 자료의 `data/processed/raw/detect-person-all/images/`에서 링크를 복사한다.
  `images/` 아래의 101·110 원본은 각각 `data/raw/`로 연결된다.
  `aihub110-frames`는 `../../aihub110-frames`를 거쳐 표준본을 읽는다.

확인 방법은 다음과 같다.

1. `lab`의 임시 폴더에 작은 복제본을 만들었다. 원본 폴더 2개와 추출 폴더 1개를 링크로 걸었다.
2. 복제본에 `dvc add`를 실행했다. 포인터에는 링크가 아닌 파일 1개만 들어갔다.
3. 실제 `detect-person-all`에도 실행했다. 7초 걸렸다. 포인터의 파일 수는 8개다.

### 1.2 100에폭 최고점 복원

[기존 학습 5건](../../records/experiments/baseline-comparison-e50.md#실행과-가중치-찾기)에서
전체 100에폭의 `weights/best.pt`와 같은 파일을 복원하려면 아래 포인터를 쓴다.
각 행의 에폭은 실제 최고점이다. 파일명의 숫자는 선택 구간의 끝이다.

| 모델 | 최고 에폭 | 복원 포인터 |
|---|---:|---|
| YOLOX-S | 90 | [best-epoch-0100.pt.dvc](../../../../outputs/workspace/detect/2026-12-08-15-11-23-000000/weights/best-epoch-0100.pt.dvc) |
| YOLO9-P2-S | 80 | [best-epoch-0100.pt.dvc](../../../../outputs/workspace/detect/2026-12-08-21-29-38-000000/weights/best-epoch-0100.pt.dvc) |
| YOLO9-S | 80 | [best-epoch-0100.pt.dvc](../../../../outputs/workspace/detect/2026-12-09-08-49-21-000000/weights/best-epoch-0100.pt.dvc) |
| D-FINE-S | 30 | [best-epoch-0050.pt.dvc](../../../../outputs/workspace/detect/2026-12-09-18-50-12-000000/weights/best-epoch-0050.pt.dvc) |
| RF-DETR-S | 30 | [best-epoch-0050.pt.dvc](../../../../outputs/workspace/detect/2026-12-10-07-08-43-000000/weights/best-epoch-0050.pt.dvc) |

기존 학습 파일 70개를 보존했다. 추가한 3개는 읽기 전용 캐시와 하드링크로 연결했다.
현재 학습 폴더의 `.pt` 경로는 73개다. `best.pt`와 보존본은 별도 파일이다.
캐시와 연결된 보존본은 직접 수정하지 않는다. 복원 대상은 보존본 경로다.
기존 평가 모델 ID와 MLflow Registry 버전은 그대로 유지한다.

프로젝트 루트와 로컬 DVC 캐시가 있는 복구 환경에서 다음 명령을 실행한다.
각 파일의 SHA-256이 포인터의 `meta.source.sha256`과 같은지 확인한다.

```bash
docker compose run --rm lab sh -eu -c '
  cd outputs/workspace/detect
  dvc checkout 2026-12-08-15-11-23-000000/weights/best-epoch-0100.pt.dvc \
    2026-12-08-21-29-38-000000/weights/best-epoch-0100.pt.dvc \
    2026-12-09-08-49-21-000000/weights/best-epoch-0100.pt.dvc \
    2026-12-09-18-50-12-000000/weights/best-epoch-0050.pt.dvc \
    2026-12-10-07-08-43-000000/weights/best-epoch-0050.pt.dvc
'
```

## 110 학습 라벨 보정 v3

[110 v3](../../../../data/processed/raw/aihub110-person-100k-long640-reviewed-s2-v2.dvc)는 v2의 이미지와 분할을 유지한다.
검수 반영 2분할의 두 번째 릴리스다.
이전 검수 이름은 `detect-person-110-100k-640-2split-v3`다.
Train 70,000장에 275375–275386을 추가하고 이미지 66527의 264954를 제외했다.
기존 275,373개 박스와 추가한 12개를 합쳐 275,385개다. Val 27,389장과 100,401개 박스는 동일하다.
Train SHA-256 앞 12자리는 `171222ca2287`, Val은 `748a563912a4`다.
전체 이미지에서 train과 val 사이에 동일한 SHA-256은 없었다.

디렉터리 MD5 앞 12자리는 `cd0c1eb109cd`다. v2와 같은 구성의 7개 파일에
`delta.csv`와 `removed.csv`를 더해 9개를 추적한다. [학습 YAML](../../../../configs/data/aihub110-person-100k-long640-reviewed-s2-v2.yaml.dvc)은 별도 포인터다.
DVC 캐시와 [110 v2의 공유 이미지](#2분할-v2)를 준비한 빈 복구 환경에서 실행한다.

```bash
docker compose run --rm lab sh -ec '
  name=aihub110-person-100k-long640-reviewed-s2-v2
  dvc checkout "data/processed/raw/$name.dvc" "configs/data/$name.yaml.dvc"
  cd data/processed/raw
  test -d detect-person-110-100k-640-2split-v2/images
  ln -sT "$name" detect-person-110-100k-640-2split-v3
  ln -sT ../detect-person-110-100k-640-2split-v2/images "$name/images"
'
```

새로 생성할 때는 v3 폴더와 학습 YAML이 없는 환경에서
`docker compose run --rm lab python scripts/data/review_train.py`를 실행한다.
[설정](../../../../configs/prep/review_train.yaml)의 검수표 경로에 승인된 두 CSV가 필요하다.
[변환 코드](../../../../src/data/review_train.py)는 두 표와 원본 라벨 해시를 대조한 후
학습 라벨, 이미지별 인원 수와 요약을 갱신하고 val 파일은 그대로 복사한다.
생성 시각이 메타데이터에 포함되므로 기존 버전의 바이트 단위 복원에는 DVC를 사용한다.
[검수 화면](../../../../README.md#보정된-v3-확인)에서 보정 이미지를 확인한다.

## 2분할 v2

혼합과 110 전용의 640 해상도 검증셋을 각각 DVC로 추적한다.
각 포인터에는 COCO JSON 두 개와 manifest, issues, exclusions, metadata, splits가 포함된다.
공유 이미지가 있는 원본 가공본을 함께 복원해야 한다.

| 가공본 | DVC 디렉터리 MD5 앞 12자 | 파일 수 | 이미지 위치 |
|---|---|---:|---|
| [혼합 v2](../../../../data/processed/raw/multisource-person-long640-filtered-s2-v1.dvc) | `c7cd16ea6711` | 7 | [혼합 원본](../../../../data/processed/raw/detect-person-all-640.dvc) |
| [110 v2](../../../../data/processed/raw/aihub110-person-100k-long640-filtered-s2-v1.dvc) | `89b7ba55db2f` | 7 | [110 원본](../../../../data/processed/raw/aihub110-person-100k-long640-s3-v1.dvc) |

학습 YAML은 [혼합](../../../../configs/data/multisource-person-long640-filtered-s2-v1.yaml.dvc)과
[110](../../../../configs/data/aihub110-person-100k-long640-filtered-s2-v1.yaml.dvc)의 포인터에서 복원한다.
두 데이터셋의 라벨과 분할이 바뀌면 해당 포인터와 YAML을 함께 갱신한다.
변경 전의 SHA-256 요약값과 DVC MD5는 계산 대상이 다르다.

다음 명령은 두 필터링본만 필요한 빈 복구 환경에서 실행한다.
DVC 캐시가 필요하다. 비추적 중간본은 생략한다.
이미지는 최종 원본에 직접 연결한다.
기존 경로가 있으면 덮어쓰지 않고 중단한다.
전체 복구 절차는 [이름 변경 후 포인터 찾기](#이름-변경-후-포인터-찾기)를 따른다.

```bash
docker compose run --rm lab bash -eu -c '
restore_pair() {
  local base=$1 label=$2 legacy=$3
  local dir=data/processed/raw
  dvc checkout "$dir/$base.dvc" "$dir/$label.dvc" "configs/data/$label.yaml.dvc"
  ln -sT "$label" "$dir/$legacy-2split-v2"
  ln -sT "../$base/images" "$dir/$label/images"
  test -d "$dir/$label/images"
}
restore_pair detect-person-all-640 multisource-person-long640-filtered-s2-v1 detect-person-all-640
restore_pair aihub110-person-100k-long640-s3-v1 aihub110-person-100k-long640-filtered-s2-v1 detect-person-110-100k-640
ln -sT aihub110-person-100k-long640-s3-v1 data/processed/raw/detect-person-110-100k-640'
```

복원한 두 링크의 최종 경로를 확인한다.

```bash
docker compose run --rm lab sh -ec '
for base in detect-person-all-640 detect-person-110-100k-640; do
  target="data/processed/raw/$base-2split-v2/images"
  test -d "$target"
  test "$target" -ef "data/processed/raw/$base/images"
  readlink -f "$target"
done'
```

혼합과 110 전용 순서로 각 원본의 `images` 경로가 나온다.
위 두 필터링본만 복원할 때는 최종 폴더가 같은지 확인한다.
전체 복원은 등록 목록의 `links`와 링크 문자열까지 같아야 한다.
이때는 원래 `-2split` 중간 폴더도 함께 복원한다.
검사가 멈추면 원본 복원 여부와 기존 링크의 대상을 확인한다.

## 2. 명령

모든 명령은 `lab`에서 실행한다. `dvc`는 `dev` 그룹에 있다(`uv.lock` 기준 3.67.1).

```bash
docker compose run --rm lab dvc status                      # 작업 폴더와 포인터 비교
docker compose run --rm lab dvc stage list --all --name-only
docker compose run --rm lab dvc status weights/LibreYOLOXs.pt.dvc
# 로컬 캐시에서 평가용 최고점 5개만 복원
docker compose run --rm lab sh -eu -c 'dvc checkout outputs/workspace/detect/*/weights/best-epoch-0050.pt.dvc'
# 외부 원본, 최고점과 종료본 17개를 모두 복원
docker compose run --rm lab sh -eu -c 'dvc checkout weights/*.pt.dvc outputs/workspace/detect/*/weights/*-epoch-*.pt.dvc'
```

- [학습 연장](../training/training-logging-design.md#학습-연장) 전에 고정한 최고점과 종료본을 각각 등록한다.
- `dvc add --no-relink <가중치 경로>`로 파일 옆에 포인터를 만든다.
- 외부 원본은 [포인터 예시](../../../../weights/LibreYOLO9s.pt.dvc)처럼 `meta.source`에 배포처, 파일명, 데이터셋과 전체 SHA-256을 적는다.
- 학습 가중치는 `meta.source`에 학습 UUID와 실행 폴더, 보관 경로, 실제 에폭과 SHA-256을 적는다.
  `meta.initial_weights`에는 실제 학습 입력의 경로와 해시를 적는다.
- `dvc status <포인터 경로>`로 확인한다. 등록한 파일은 덮어쓰지 않는다.
- 그다음 바뀐 `.dvc` 파일을 git에 커밋한다.
- 원격 저장소를 정하면 `dvc push`로 올리고 `dvc pull`로 복원한다.

## 3. 현재 상태

- 2026-12-24에 [사본 통합 후 복원 시험](../../records/datasets/dataset-migration-results.md#4-실행-기록과-복원-검증)을 마쳤다.
  가공본·설정 포인터 19개와 비추적 보존본으로 실제 폴더 17개를 복원했다.
  링크 도구로 호환·공유 링크 23개를 만들었다. 가중치는 이 집계에서 제외했다.

- 2026-12-22에 full 데이터 9개와 학습 YAML 7개를 빈 작업 폴더에서 복원했다. 파일 203,725개의 SHA-256을 대조했다. 가중치 포인터 17개를 포함해 총 33개다.

- 2026-12-21에 포인터 31개를 확인했다. 데이터 8개, YAML 6개, 가중치 17개다.
- 전체 최고점 5개를 빈 작업 폴더에서 DVC로 복원했다. SHA-256이 원본과 모두 일치했다.

- 2026-12-20에 `dvc stage list --all`로 포인터 28개를 확인했다. 가공 데이터 8개, YAML 6개, 가중치 14개다.
- [.gitignore](../../../../.gitignore)의 `?*`는 이름이 한 글자 이상인 경로에 적용한다. `*`만 쓰면 DVC가 상위 폴더까지 무시할 수 있다.
- 별도 캐시와 빈 작업 폴더에서 가중치 14개를 `dvc checkout`으로 복원했다. 전체 SHA-256이 원본과 일치했다.

- 저장소에 공유된 원격 설정이 없다.
- 2026-12-06에 `lab`에서 `dvc remote list`를 실행했다. 결과는 0개였다.
- 새 기준 데이터의 작업 폴더와 포인터 일치를 확인했다. 원격 복원은 검증하지 않았다.
- 2026-12-07에 혼합 데이터셋 포인터 3개를 등록했다. `dvc status` 결과는 `Data and pipelines are up to date.`다.

## 4. 학습 기록과의 연결

[출처 수집 코드](../../../../src/tracking/provenance.py)는 세 종류의 해시를 구분한다.

| 기록 | 계산 대상 |
|---|---|
| `dataset_hash` | 정상 DVC 포인터의 `outs[0].md5` 앞 12자리 |
| `split_hash` | 분할 파일의 SHA-256 앞 12자리 |
| `dataset.dvc.metadata_sha256` | 포인터 파일 자체의 SHA-256 |

`-2split` 또는 `-2split-v숫자` 가공본에 포인터가 없을 때는 예외다.
새 이름은 공유 이미지 설정과 실제 두 분할을 확인한다.
손상된 포인터에는 이 예외를 적용하지 않는다.
`annotations/train.json`, `annotations/val.json`, `manifest.csv` 순으로 각 SHA-256 문자열을 잇는다.
이를 다시 SHA-256으로 계산해 앞 12자리를 쓴다.
필수 입력이 빠지거나 계산 근거가 없으면 `unknown`이다.
이 대체값으로 DVC 복원 가능 여부를 판단할 수 없다.

- 과거 `person`의 태그는 `8798e7843585`다.
  통합 후 새 실행은 표준본의 `e0262ad50dda`를 쓴다.
  `person-2split`의 파일 기반 값은 `8b8296106e56`이다.
- `detect-person-all`의 태그는 `4f795902b605`다. `detect-person-all-mini`는 `unknown`이다.
- `detect-person-all-640`의 태그는 `269afce45384`다.
  폴더 이름을 바꾸면서 `metadata.yaml`의 `name`을 갱신했다. 이전 실행에는 당시 해시가 남는다.
  [필수 태그](../tracking/mlflow-tracking-spec.md#52-필수-tags)

`run.json`의 `dataset.dvc`에 추적 여부와 포인터 정보를 기록한다.
이미지 폴더가 외부 가공본을 가리키면 `dataset.dvc.images`도 기록한다.
포인터 유무와 실제 파일의 전체 일치 검사는 구분한다.
([training-logging-design 후속 범위](../training/training-logging-design.md#후속-범위))

## 5. 정해야 할 것

- [ ] DVC 원격 저장소의 위치.
- [ ] 현재 제외한 표본 데이터셋과 나머지 후보 가중치 2개를 추적할지.
- [x] `detect-person-all/images/` 링크 처리. DVC는 링크를 따라가지 않는다(1.1절).
- [x] 640 해상도 [2분할 v2](#2분할-v2)의 공유 이미지 링크 복원 절차.
- [x] 원본 해상도 `detect-person-all/images/`의 내부 링크 복원. 별도 보관한 링크 목록이 필요하다.

관련 페이지: [dataset-split-plan](../../plans/phase_0/data/dataset-split-plan.md), [overview](../../overview.md)
