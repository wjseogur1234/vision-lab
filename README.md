# vision-lab

CCTV 영상에서 보행자를 찾는 모델을 학습하고 비교한다.
AI Hub 101(시내도로)과 110(어린이 보호구역)의 사람 상자를 `person` 한 클래스로 다룬다.
같은 장면에서 모델이 놓친 사람과 잘못 검출한 상자를 확인할 수 있다.

| 하려는 일 | 시작할 곳 | 결과 확인 |
|---|---|---|
| 폴더와 웹 화면에서 같은 실행 찾기 | [조회 방법](#실행-폴더와-로그) | [실행별 위치](outputs/reports/index.md#실행별-위치) |
| 실행 로그·결과물·연관 실행 확인 | [MLflow에서 실행 찾기](#mlflow에서-실행-찾기) | [기존 5개 실험의 전체 실행](http://127.0.0.1:5000/#/compare-experiments/s?experiments=%5B%2210%22%2C%2211%22%2C%2212%22%2C%2213%22%2C%229%22%5D) |
| 처음 설치하고 설정 확인 | [환경 구성](#환경-구성) → [빠른 시작](#빠른-시작) | 학습할 모델, 데이터셋, 에폭 수 |
| 101 원본으로 한 에폭 학습 | [원본에서 새로 만들기](#원본에서-새로-만들기) → [학습](#학습) | `progress.json`, `weights/` |
| 보관한 모델로 검증 | [DVC 데이터 관리](#dvc-데이터-관리) → [기존 가중치 평가](#기존-가중치-평가) | `metrics.json`, `per_image.csv` |
| 두 모델의 오류 비교 | [두 평가 실행 비교](#두-평가-실행-비교) → [평가 지표와 사례](#val-평가와-비교-자동-연결) | `comparison.csv`, FiftyOne 저장 뷰 |
| 추론용 가중치 저장 | [모델 내보내기](#추론용-모델-내보내기) | `outputs/models/`의 `.pt` 파일 |

[위키 목차](docs/wiki/index.md) · [용어집](docs/wiki/GLOSSARY.md) · [코드 배치](#코드-배치) · [커밋 전 검사](#커밋-전-검사)

## 실험 흐름과 디렉토리 구조

```mermaid
flowchart TB
    G["Git · 코드와 설정"] --> L["Docker Compose · lab"]
    D["DVC · 데이터셋과 선택한 가중치"] --> L
    L --> T["학습"]
    T -->|체크포인트| E["평가"]
    T --> I["단독 추론"]
    I -->|예측 재사용 시| E
    E -->|평가 A와 B| C["비교 · B − A"]
    T & I & E & C --> M["MLflow · 실행 기록과 게시한 파일"]
    M --> U["MLflow UI · 지표와 연관 실행"]
    M -->|새 val 실행| R["등록 UID · 분할 · 파일 확인"]
    M -->|과거 실행| S["선택 대기"]
    S -->|fiftyone.review=true| R
    D -->|val 이미지 · 정답 · 메타데이터| F["FiftyOne · 데이터셋 UID별 검증본"]
    R -->|평가| P["모델별 예측과 오류 필터"]
    R -->|비교| V["개선 · 악화 사례"]
    P & V --> F
    F -->|Saved View 링크와 상태| U
```

[MLflow](http://127.0.0.1:5000)에서 학습·평가·비교 이력을 찾는다.
[FiftyOne](http://127.0.0.1:5151)에서 [새 val 실행과 선택한 과거 실행](#val-평가와-비교-자동-연결)을 확인한다.
[저장 구조와 검수 흐름](docs/wiki/specs/tracking/experiment-classification-log-design.md#7-outputs와-mlflow-fiftyone에서-실행-찾기)에서 실행별 원본과 작업 링크를 구분할 수 있다.
학습, 평가, 비교는 각각 실행한다. 자동 연결은 MLflow에 게시한 평가와 비교를 대상으로 한다.

```text
vision-lab/
├── .env                                 # Docker 경로와 검수 옵션, 앱 주소
├── docker/                              # Dockerfile과 Compose 설정
│   ├── compose.yaml                      # 기본 서비스
│   ├── compose.fiftyone-val.yaml         # val 평가와 비교 자동 연결
│   ├── compose.fiftyone-manual.yaml      # 수동 검수
│   └── compose.{isolate,mlflow-browser,preserve}.yaml  # 이관 검증
├── pyproject.toml, uv.lock              # 의존성과 버전
├── configs/                             # 학습·추론·평가 등 작업별 YAML
├── scripts/                             # 실행 명령
│   ├── data/, train/, infer/, eval/, export/
│   ├── tracking/                        # 이관과 동기화
│   └── review/                          # val 등록과 자동 검수 앱
├── src/                                 # 처리 로직
│   ├── data/, train/, infer/, eval/
│   └── workflows/, tracking/, utils/
├── .dvc/                                # DVC 설정과 로컬 캐시
├── data/
│   ├── raw/                             # 읽기 전용 원본
│   ├── interim/                         # 전처리 중간 파일
│   ├── processed/
│   │   ├── raw/                         # 전체 가공본과 DVC 포인터
│   │   ├── smoke/                       # 파이프라인 확인용 소규모 표본
│   │   └── catalog/                     # 자동 생성된 계보와 실험 목록
│   └── registry/                        # 데이터셋 등록 정보
├── weights/                             # 외부 가중치
├── outputs/                             # 실험 기록과 검수 자료
├── tests/
└── docs/
```

## 환경 구성

호스트에 Docker Compose, NVIDIA 드라이버와 NVIDIA Container Toolkit이 필요하다.
모든 명령은 프로젝트 루트에서 실행한다.
전처리·학습·추론·평가는 `lab` 컨테이너에서 실행한다.

1. 루트에 `.env`가 없으면 [환경 예시](.env.example)를 복사한다.
   실제 환경 파일은 Git과 이미지 빌드에서 제외한다.

   ```bash
   test -f .env || install -m 600 .env.example .env
   ```

2. 같은 `.env`에 [호스트 경로와 검수 모드](#docker-호스트-경로)를 지정한다.
   앱 주소도 함께 지정한다. 아래는 같은 호스트에서 접속할 때의 예시다.

   ```dotenv
   FIFTYONE_PUBLIC_URL=http://127.0.0.1:5151
   MLFLOW_PUBLIC_URL=http://127.0.0.1:5000
   MLFLOW_TRACKING_URI=http://mlflow:5000
   ```

   기존 설치에서는 원본과 백업 경로를 유지한다.
   MLflow의 호스트 포트는 `5000`, FiftyOne은 `5151`로 고정한다.
   공개 주소는 브라우저 링크에만 사용한다.
3. 설정을 확인하고 이미지를 빌드한다.

   ```bash
   docker compose config --quiet
   docker compose build lab
   git config --local core.hooksPath .githooks
   ```

[환경 예시](.env.example)에는 주석과 빈 변수만 둔다.
실제 값은 프로젝트 루트의 `.env` 한 곳에 적는다.

| 구분 | 설정 내용 |
|---|---|
| Docker 실행과 호스트 경로 | `COMPOSE_FILE`, 빌드 사용자, [마운트 경로](#docker-호스트-경로) |
| 앱 주소와 실험 추적 | `FIFTYONE_PUBLIC_URL`, `MLFLOW_PUBLIC_URL`, `MLFLOW_TRACKING_URI` |
| FiftyOne 검수 | 기본 검수 경로, 동기화 옵션, [수동 검증본 이름](#검증본만-수동으로-연결) |
| 이관 검증 | [격리 사본과 브라우저 설정](src/migrations/README.md#복제-실행) |

프로젝트 루트에서 `docker compose`를 실행하면 `.env`의 `COMPOSE_FILE`로 YAML을 찾는다.
컨테이너 안의 프로젝트 루트는 `/app`이다.
셸에 지정한 값이 파일보다 우선한다. 필수 변수가 비면 실행을 중단한다.

[Compose](docker/compose.yaml)는 루트 `.env`의 `UID`와 `GID`를 두 이미지에 전달한다.
[lab](docker/Dockerfile)의 실행 계정과 [FiftyOne](docker/Dockerfile.fiftyone)의 실행 계정 및 새 `/state` 폴더에 적용한다.
생략한 항목은 `1000`을 쓴다. 호스트에서 `id -u`와 `id -g`로 확인한다.
ID 변경 후에는 `docker compose build lab fiftyone`으로 다시 빌드한다.
기존 검수 볼륨의 소유권은 바뀌지 않으므로 재시작 전에 새 계정의 쓰기 권한을 확인한다.

[Compose](docker/compose.yaml)가 서비스별 `environment`에 선언한 값만 컨테이너로 전달한다.
`src/`와 작업 YAML은 실행 환경에서 값을 읽는다. `configs/`에는 별도 환경 파일을 두지 않는다.

- 브라우저 주소는 [실험·검수 링크](src/tracking/review_links.py)와 [카탈로그](src/utils/dataset_catalog.py)에 쓴다.
- `MLFLOW_TRACKING_URI`는 학습·추론·평가·비교·내보내기와 자동 검수의 API 접속 주소다.
  Hydra가 `${oc.env:MLFLOW_TRACKING_URI}`을 실행 시점에 해석한다.
  브라우저 접속 주소만 바꿀 때는 내부 주소를 유지한다.
  격리 검증은 복제 서버에만 연결한다.

아래 명령은 학습을 시작하지 않고 적용할 설정을 출력한다.

```bash
docker compose run --rm --no-deps lab python scripts/train/run_training.py --cfg job --resolve
```

### Docker 호스트 경로

`COMPOSE_FILE`의 파일 경로는 프로젝트 루트 기준이다.
마운트와 빌드의 상대 경로는 첫 번째 YAML이 있는 `docker/` 기준이다.
상위 변수는 참조하는 변수보다 먼저 둔다.
`RAW_DATA_DIR`에는 `data/raw/`의 링크가 가리키는 외부 원본의 상위 폴더를 절대 경로로 적는다.
이 폴더는 읽기 전용이다. 외부 백업을 쓸 때만 `BACKUP_DIR`에 절대 경로를 지정한다.

아래는 저장소 안에서 데이터와 출력을 관리하는 경우의 설정이다.
기본 Compose 파일을 먼저 해석하므로 val 모드와 수동 모드에서도 검수 경로 세 개를 지정한다.

```dotenv
COMPOSE_FILE=docker/compose.yaml:docker/compose.fiftyone-val.yaml
PROJECT_DIR=..
DATA_DIR=${PROJECT_DIR}/data
OUTPUTS_DIR=${PROJECT_DIR}/outputs
REVIEW_BASE_DIR=${DATA_DIR}/processed/raw/aihub110-person-100k-long640-s3-v1
REVIEW_DATASET=aihub110-person-100k-long640-filtered-s2-v1
REVIEW_AUDIT_DIR=${OUTPUTS_DIR}/fiftyone/audit/train/detect-person-110-100k-640/train-review-v1
```

- 수동 검수에서는 [검증본 설정](#검증본만-수동으로-연결)의 파일 목록과 두 등록 이름을 지정한다.
- 격리 이관은 [사본 폴더](src/migrations/README.md#복제-실행)를 지정한다.
  `MLFLOW_BROWSER_CONTAINER`는 브라우저 검증에서만 쓴다.
- `OUTPUTS_DIR`을 변경하면 MLflow는 그 아래 `mlflow/`에 기록한다.
  `lab`에서는 같은 폴더가 `/app/outputs/mlflow`로 보인다.

`DATA_DIR`과 `OUTPUTS_DIR`을 변경할 때는 기존 하위 구조와 링크를 유지한다.
경로 설정만으로 기존 데이터가 이동하지 않는다.
아래 명령으로 실제 연결할 경로를 확인한다.
실행 중인 서비스의 호스트 경로를 바꿨다면 확인 후 해당 서비스를 다시 생성한다.

```bash
docker compose --profile review config --quiet
docker compose --profile review config
```

특정 YAML을 `-f`로 직접 선택할 때는 루트의 환경 파일도 명시한다.
아래 명령은 기본 서비스만 선택해 설정을 검사한다.

```bash
docker compose --env-file .env -f docker/compose.yaml --profile review config --quiet
```

### 원본 데이터 연결

원본을 읽거나 학습할 때는 `data/raw/` 아래에 데이터셋별 심볼릭 링크를 둔다.
아래는 `RAW_DATA_DIR=/mnt/aihub`인 경우의 101 예시다.
첫 줄을 실제 경로로 바꾼다. 기존 링크가 있으면 대상을 먼저 확인한다.

```bash
raw_root=/mnt/aihub
dataset='101.교통문제_해결을_위한_CCTV_교통_데이터(시내도로)'
ln -s "$raw_root/$dataset" data/raw/
docker compose run --rm lab ls -d "data/raw/$dataset/01.데이터"
```

마지막 명령이 `01.데이터` 경로를 출력하면 컨테이너에서 원본을 읽을 수 있다.
경로를 찾지 못하면 `.env`의 `RAW_DATA_DIR`과 `raw_root`가 같은지 확인한다.
[학습 전 검사](src/train/checks.py)는 `data/raw/`의 일반 폴더와 끊어진 링크를 거부한다.

## 빠른 시작

설치 직후에는 아래 명령으로 학습 설정만 확인한다.
데이터셋이나 가중치를 생성하지 않으며 MLflow 서버도 필요 없다.

```bash
docker compose run --rm lab python scripts/train/run_training.py experiment=smoke --cfg job --resolve
```

출력에서 다음 네 값을 확인한다.

| 설정 | 예상값 | 의미 |
|---|---|---|
| `model.id` | `yolox-s` | 기본 검출 모델 |
| `data` | `aihub101-person-mini-s2-location-v2` | 101에서 뽑은 소규모 표본 |
| `train.epochs` | `1` | 전체 학습 표본을 한 번 사용 |
| `tracking.kind` | `none` | 로컬에만 기록 |

직접 학습하려면 [101 표본을 만든 뒤](#원본에서-새로-만들기) [스모크 학습](#학습)을 실행한다.
기존 모델을 평가할 때는 새 학습이 필요 없다.

## 데이터셋 만들기

### 가공 데이터 경로

[데이터셋 카탈로그](data/processed/catalog/README.md)에서 원천별 구성을 확인한다.
[계보](data/processed/catalog/lineage.md)의 실선은 부모와 파생본을 잇는다.
실행 수를 누르면 학습·평가·비교 목록으로 이동한다.
모델명은 MLflow Run을, 검수 링크는 FiftyOne 등록본을 연다.

`data/raw/`는 외부 원본을 읽는 경로다. `data/processed/raw/`에는 학습·평가용 가공본을 둔다.
기존 릴리스 키의 `full/`은 전체 데이터 프로필을 뜻한다. 물리 경로의 `raw/`와 대응한다.
전처리 결과를 게시하거나 실행 색인을 바꾸면 [생성기](src/data/catalog.py)가 목록을 갱신한다.
Git에는 생성 코드를 보관한다. 처음 설치하거나 DVC 복원 후에는 다음 명령으로 다시 만든다.

```bash
docker compose run --rm lab python -m data.catalog
```

실험 목록은 `outputs/workspace/detect/experiments.csv`를 읽는다.
다른 장비에서 실험을 복원했거나 MLflow에서 직접 변경한 경우 [실험 색인](#데이터셋별-평가-색인)을 갱신한다.


| 용도 | 위치 | 선택 방법 |
|---|---|---|
| 학습·평가·추론 | `data/processed/raw/<이름>/` | 기본값 `dataset_scope=raw` |
| 작동 확인용 표본 | `data/processed/smoke/<이름>/` | 전처리·평가 시 `dataset_scope=smoke` |
| 이미지·객체 메타데이터 | 각 용도 폴더의 `metadata/<이름>/` | 평가와 같은 용도를 지정한다 |

학습의 `data`, 추론·평가의 `dataset`, 비교의 `dataset.ref`에 기존 이름,
검증된 UID, 표준 이름 또는 릴리스 키를 쓴다.
[등록 목록](data/registry/datasets.yaml)의 `path`가 실제 위치다.
입력과 명시한 경로가 다르면 실행을 중단한다.
학습 설정은 [학습 YAML](configs/data/)에서 읽는다.
[표준 이름 읽기](docs/wiki/GLOSSARY.md#표준-이름-읽기)에서 `multisource`, `long640` 등의 뜻을 확인한다.
[이전 이름 대응표](docs/wiki/records/datasets/dataset-migration-results.md)에 보류한 혼합본도 기록했다.
스모크 설정의 기본값은 이전 표본 이름이다. 확인용 데이터와 YAML은 정리했다.
실제 스모크 학습에는 [새 표본](#원본에서-새로-만들기)의 이름을 지정한다.
COCO 생성과 분할 통합, 크기 변환은 이름에 독립된 `mini` 토큰이 있는 표본을 기본적으로 smoke에 둔다.
분할 통합과 크기 변환은 `--scope smoke`로도 지정할 수 있다. 110 공유 프레임은 raw에서 읽는다.
2026-12-30에 기존 Run의 가공 경로와 관련 파일 해시도 갱신했다. Run ID와 지표 값은 유지했다.
MLflow의 Dataset Source는 실제 폴더를 가리킨다. `dataset.previous_path`는 새 루트 아래 이전 이름을 가리킨다.
[이전 경로 해석](src/utils/dataset_paths.py)은 학습 데이터 출처와 평가 입력을 읽을 때 적용한다.
가공 데이터의 이전 이름은 `raw/` 안에 상대 링크로 유지한다. 이전 `full/` 폴더는 만들지 않는다.
새 폴더와 기존 링크는 같은 데이터를 가리킨다.
기존 경로로 파일을 수정하면 새 폴더에도 반영되므로 읽기 전용으로 사용한다.
101의 `person`과 `person-2split`은 각각 `aihub101-person-s3-location-v1`과
`aihub101-person-s2-location-v1`에 연결된다. 이전 FiftyOne 등록 ID는 별도로 유지한다.
혼합 학습본은 `data/processed/raw/detect-person-all-640`에서 읽는다.
기존 학습 5건의 MLflow 입력도 이 폴더를 가리킨다.
외부 도구에서는 실행 조회 결과의 `current_path`를 사용한다.
데이터셋 내부의 `images/` 링크와 복원 절차는
[DVC 규격](docs/wiki/specs/data/dvc-tracking.md#2분할-v2)을 따른다.

### 데이터셋과 과거 실행 찾기

기존 110 검증 필터링본의 조회 예시다.
첫 명령은 원본을 읽어 전체 해시를 다시 계산한다.
둘째 명령은 과거 실행의 ID와 입력별 근거를 조회한다.

```bash
docker compose run --rm lab python src/migrations/dataset_identity/audit_dataset_identity.py full/aihub110-person/100k-long640-filtered-s2/v1
docker compose run --rm lab python scripts/eval/find_dataset_runs.py full/aihub110-person/100k-long640-filtered-s2/v1
```

이전 혼합 학습의 입력 이름과 현재 경로는 다음 명령으로 대조한다.

```bash
docker compose run --rm lab python scripts/eval/find_dataset_runs.py detect-person-all-640
```

`original_path`는 당시 입력 이름을 현재 가공 루트 아래에 표시한다.
`current_path`는 `data/processed/raw/detect-person-all-640`이다.
`status=conflict`인 행은 `reason`을 확인한다. 새 키로 자동 연결하지 않는다.

이력은 [실행 입력 색인](data/registry/run-inputs.csv)과 원본 Run으로 확인한다.
실행의 `dataset_hash`와 `split_hash`는 기존 의미를 유지한다.
전체 구성은 `dataset_digest`, 실제 분할은 `split_digest`로 대조한다.
평가용 `input_digest`는 실제 표본, COCO ID와 클래스 매핑을 포함한다.
검증하지 못한 입력과 분할 간 중복은 신규 릴리스 자동 연결에서 제외한다.
명명 규칙은 [ADR-0013](docs/wiki/specs/adr/adr-0013-dataset-release-identity.md)을 따른다.

준비한 자료에 맞는 절차를 하나 고른다.

| 가지고 있는 자료 | 진행 방법 |
|---|---|
| AI Hub 101 원본 | [원본에서 새로 만들기](#원본에서-새로-만들기) |
| 기존 train·val·test 가공본 | [val과 test 통합](#기존-3분할에서-전환) 후 640 축소본은 [평가용 v2 생성](#기존-학습을-유지한-평가용-v2) |
| v2 포인터와 로컬 DVC 캐시 | [가공 데이터 복원](docs/wiki/specs/data/dvc-tracking.md#2분할-v2) 후 공유 이미지 링크를 확인한다 |

`-2split`은 학습(train)과 검증(val) 두 분할을 뜻한다.
초기 목표는 양성 이미지 기준 70%와 30%다.
평가용 v2는 학습셋을 유지하고 검증셋에서 중복 촬영 묶음을 제외했다.
기존 학습을 재현할 때는 해당 실행에 기록한 원래 데이터셋을 쓴다.

### 원본에서 새로 만들기

[101 원본을 연결](#원본-데이터-연결)한 뒤 이미지와 라벨의 대응표를 만든다.
이미 `data/interim/raw-manifests/101/manifest.csv`가 준비됐다면 다음 단계로 넘어간다.

```bash
docker compose run --rm lab python scripts/data/build_raw_manifest.py 'dataset=[101]'
```

처음 학습을 확인할 때는 보행자가 있는 이미지의 6.5%를 뽑아 표본을 만든다.
[기본 설정](configs/prep/build_coco.yaml)은 검토한 장소 배정 파일 `aihub101-ped-v2-2split.splits.yaml`을 읽는다.

새 구성에서는 `name`을 생략한다. `release`는 양의 정수다.
폴더와 학습 YAML 중 하나라도 있으면 발급을 중단한다.
이 저장소의 101 표본 2분할은 과거에 v1과 v2를 사용했다.
아래 예시는 비어 있는 v3를 사용한다.
같은 버전이 이미 있으면 기존 결과와 생성 조건을 먼저 확인한다.

```bash
docker compose run --rm lab python scripts/data/build_coco.py dataset_scope=smoke fraction=0.065 release=3
```

결과 폴더는 `data/processed/smoke/aihub101-person-mini-s2-location-v3/`다.
학습 설정은 `configs/data/aihub101-person-mini-s2-location-v3.yaml`이다.
새 결과의 `release.yaml`에는 빌드 ID와 입력 지문을 기록한다.
원본과 복원본을 대조한 뒤 등록 목록에 반영한다.

<details>
<summary>이전 방식으로 생성할 때만 name 지정</summary>

`name`을 지정하면 이전 생성 방식을 쓴다. `release`는 함께 지정하지 않는다.

```bash
docker compose run --rm lab python scripts/data/build_coco.py dataset_scope=smoke name=person-mini-2split fraction=0.065
```

출력한 데이터셋 이름을 확인한다.
첫 생성 결과는 `data/processed/smoke/person-mini-2split/`과 `configs/data/person-mini-2split.yaml`이다.
같은 폴더나 YAML이 있으면 이름 끝에 `-v2`, `-v3` 순으로 붙인다.
이 경우 [학습](#학습) 명령에도 `data=person-mini-2split-v2`처럼 실제 이름을 지정한다.
원본 출처는 가공 폴더의 `metadata.yaml`에 남는다. [이름 규칙](docs/wiki/specs/adr/adr-0005-processed-dataset-names.md)

기존 `person-2split` 방식의 생성 명령도 같은 번호 정책을 따른다.

```bash
docker compose run --rm lab python scripts/data/build_coco.py name=person-2split splits@split_plan=aihub101-ped-v2-2split.splits
```

</details>

기준선 학습은 [기본 101 릴리스](#기준선-학습)를 사용한다.
새 장소 배정안을 검토할 때만 다음 명령을 실행한다.

```bash
docker compose run --rm lab python scripts/data/propose_splits.py
```

결과는 `configs/prep/splits/aihub101-ped-v2-2split-proposal.splits.yaml`이다.
검토 후 적용하려면 `build_coco.py`의 분할 인수를 `splits@split_plan=aihub101-ped-v2-2split-proposal.splits`로 바꾼다.
원본에서 표본을 다시 뽑으면 기존 val과 test를 합친 결과와 달라질 수 있다.

### 기존 3분할에서 전환

`data/processed/raw/`과 `data/processed/smoke/` 아래의 기존 가공본 중 필요한 이름만 전달한다. 아래 예시는 네 가공본이 모두 있을 때 쓴다. 이미 만든 버전은 덮어쓰지 않는다.

```bash
docker compose run --rm lab python scripts/data/merge_validation.py person person-mini detect-person-all-640 detect-person-110-100k-640
docker compose run --rm lab python scripts/data/build_metadata.py dataset=detect-person-all-640-2split
docker compose run --rm lab python scripts/data/validate_dataset.py dataset=detect-person-all-640-2split
```

`train.json`은 그대로 복사한다. val 뒤에 test를 붙이고 test의 이미지 ID와 라벨 참조를 함께 바꾼다.
이미지는 원본 경로를 공유한다. 원본 폴더를 보존한다.
두 640 해상도 `-2split-v2` 데이터셋과 학습 YAML을 DVC에 등록했다.
[가공 데이터 복원 절차](docs/wiki/specs/data/dvc-tracking.md#2분할-v2)를 따라 공유 이미지를 연결한다.
DVC 포인터가 없는 `-2split` 버전의 실행 기록에는
train과 val의 COCO JSON, manifest의 SHA-256을 순서대로 이어 다시 해시한 앞 12자리를 쓴다.
이 값은 이미지 내용을 포함하지 않는다.

통합 val에는 독립 test가 없다. 이전 15% 검증 지표와 구분한다.
기존 학습 기록과 가중치는 유지한다. v2에서 다시 평가해도 학습 기록의 최고 에폭은 바뀌지 않는다.
[평가 프로토콜](docs/wiki/specs/evaluation/evaluation-protocol.md#4-val과-test)을 따른다.

### 기존 학습을 유지한 평가용 v2

기본 평가는 `multisource-person-long640-filtered-s2-v1`을 쓴다.
기존 이름은 `detect-person-all-640-2split-v2`다.
110 검수용 평가는 `aihub110-person-100k-long640-filtered-s2-v1`을 지정한다.
기존 `detect-person-110-100k-640-2split-v2`도 같은 입력을 읽는다.
기존 3분할과 `-2split` 원본을 모두 준비한다. 이미 만든 v2는 덮어쓰지 않는다.

```bash
(
set -e
for base in detect-person-all-640-2split detect-person-110-100k-640-2split; do
  docker compose run --rm lab python scripts/data/filter_validation.py dataset="$base"
  docker compose run --rm lab python scripts/data/build_metadata.py dataset="$base-v2"
  docker compose run --rm lab python scripts/data/validate_dataset.py dataset="$base-v2"
done
)
```

[중복 영상 9쌍](configs/prep/exclusions/aihub110-duplicates-v1.yaml)과 분 단위 촬영 묶음을 따라 학습 영상에 연결된 검증 영상 10개를 제외한다.
`train.json`과 남은 val의 이미지·라벨 ID는 유지한다. 이미지는 원래 폴더를 공유한다.
`exclusions.csv`는 제외한 이미지와 원래 분할, `splits.yaml`은 적용된 배정과 제외 기준 해시를 담는다.
`validate_dataset.py`는 각 데이터셋의 분할 간 중복을 검사한다.
실제 혼합 학습셋과 두 val을 대조한 별도 검사 결과는 [평가 보고서](docs/wiki/records/experiments/baseline-evaluation-report.md#2분할-v2-검증-결과)에 있다.

[기존 평가용 분할](docs/wiki/records/experiments/baseline-evaluation-report.md#2분할-v2-검증-결과)을 재현했다면
`outputs/fiftyone/audit/val/<데이터셋>/report.json`에서 아래 장수를 대조한다.

| 검증셋 | val 이미지 | 정답 상자 |
|---|---:|---:|
| 혼합 v2 | 29,730장 | 89,384개 |
| 110 전용 v2 | 27,389장 | 100,401개 |

두 검증셋에는 [공통 이미지](docs/wiki/records/experiments/baseline-evaluation-report.md#두-검증셋의-110-표본-중복)가 있어 결과를 따로 보고한다.

## 학습

### 한 에폭으로 동작 확인

[101 표본](#원본에서-새로-만들기)과 YOLOX-S 초기 가중치를 준비한다.
스모크 학습은 MLflow 없이 로컬에서 학습과 저장을 확인하는 실행이다.
`data`에는 생성한 표본 이름을 넣는다. 아래는 v3를 생성한 경우다.

```bash
docker compose run --rm lab python scripts/train/run_training.py \
  experiment=smoke data=aihub101-person-mini-s2-location-v3
```

종료 로그의 저장 경로에서 `run.json`의 `status`가 `completed`인지 확인한다.
`progress.json`에는 에폭 1의 손실이 남는다.
[학습 지표 읽는 법](docs/wiki/records/libreyolo/libreyolo-metrics.md)에서 단위와 검증 기준을 확인한다.

### 기준선 학습

[학습 설정](configs/train/train.yaml)의 기본값은 YOLOX-S와 100에폭이다.
`aihub101-person-s2-location-v1` 전체 데이터셋과 선택한 모델의 초기 가중치가 필요하다.
MLflow에 기록하려면 서버를 먼저 시작한다.

```bash
mkdir -p outputs/mlflow
docker compose up -d mlflow
```

아래 명령 중 **하나**를 고른다.
로컬에만 기록하려면 학습 명령에 `tracking=none`을 추가한다.

```bash
# YOLOX-S
docker compose run --rm lab python scripts/train/run_training.py experiment=baseline

# YOLO9-P2-S
docker compose run --rm lab python scripts/train/run_training.py experiment=baseline model=yolo9_p2-s
```

[모델 설정 목록](docs/wiki/records/libreyolo/libreyolo-models.md#phase-1-설정-모델)에서 다른 모델 ID를 찾는다.
명령 끝에 `--cfg job --resolve`를 붙이면 학습 전에 최종 설정을 확인할 수 있다.

### 초기 가중치와 체크포인트

프로젝트 루트의 `weights/`에는 외부 사전학습 모델만 둔다.
[학습 초기화](configs/train/model/)와 [사전 학습 모델 평가](configs/eval/models.yaml)는 같은 외부 원본을 읽는다.
예를 들어 YOLO9-S와 P2 학습은 모두 `weights/LibreYOLO9s.pt`에서 시작한다.
파인튜닝 결과는 해당 학습의 `outputs/workspace/detect/<timestamp>/weights/`에 둔다.
새 P2 학습은 가중치 전이 후 첫 에폭 직전에 기준 가중치를 저장한다.
경로는 `<실행 폴더>/weights/initial.pt`다.
실행의 `run.json`에 기준 가중치 경로와 SHA-256을 기록한다.

P2 초기화만 확인할 때는 다음 명령을 쓴다.
0에폭 결과도 위의 실행별 경로에 저장한다.
[기존 P2 초기화 기록](docs/wiki/records/experiments/baseline-evaluation-report.md#부록-p2-초기화-확인)

```bash
docker compose run --rm lab python scripts/train/run_training.py experiment=p2_baseline
```

| 실행 폴더 안의 파일 | 용도 |
|---|---|
| `weights/best.pt` | 최고 검증 성능 평가 |
| `weights/last.pt` | 마지막으로 저장한 학습 상태에서 재개 |
| `weights/epoch-<NNNN>.pt` | 지정한 에폭의 중간 가중치 |
| `weights/best-epoch-0050.pt` | 첫 50에폭 범위에서 검증 AP가 가장 높았던 평가용 모델 |
| `weights/last-epoch-0050.pt` | 50에폭 종료 시점의 가중치와 옵티마이저 상태. 51에폭부터 연장할 때 사용한 파일 |

두 보관본은 [학습 연장](docs/wiki/specs/training/training-logging-design.md#학습-연장) 전에 고정한다.
실행 안의 `weights/`는 LibreYOLO가 직접 쓰는 폴더다. 프로젝트 루트의 `weights/`는 외부 배포 원본 전용이다.

`cache`는 `false`로 고정한다. 원본이 읽기 전용이라 디스크 캐시를 쓰지 않는다.
MLflow UI는 호스트의 `http://127.0.0.1:5000`에서 본다.
MLflow를 쓰는 새 학습은 기본으로 시스템 지표를 수집한다.
실행 화면의 **System metrics**에서 CPU·GPU 사용률과 메모리 사용량을 확인한다.
이 지표는 `lab`에서 보이는 장비의 사용량이다.
시스템 지표만 끄려면 `tracking.log_system_metrics=false`를 지정한다.

### 중단한 학습 재개

[실행 목록](outputs/workspace/detect/experiments.csv)의 `run_name`으로 기존 학습 폴더를 찾는다.
`RUN_DIR`에 `outputs/workspace/detect/`로 시작하는 해당 폴더의 상대 경로를 넣는다.
실행 폴더에 `run.json`, `.hydra/config.yaml`, `weights/last.pt`가 있어야 한다.

```bash
docker compose run --rm lab python scripts/train/run_training.py \
  resume="${RUN_DIR:?재개할 학습 폴더를 지정하세요}"
```

재개하면 처음 정한 실행 폴더와 MLflow 실행 ID를 유지한다.
`run.json`의 `resumes`에 새 시도가 남는다.
목표 에폭을 늘릴 때는 [학습 연장 절차](docs/wiki/specs/training/training-logging-design.md#학습-연장)를 따른다.

## 검증과 평가 기록

데이터 검증은 이미지와 라벨의 연결, 파일 손상과 분할 간 중복을 검사한다.
모델 평가는 예측을 정답과 비교해 검출 성능을 측정한다.

| 확인할 내용 | 결과 파일 |
|---|---|
| 데이터 검사 결과 | `outputs/fiftyone/audit/val/<데이터셋>/report.json`, `issues.csv` |
| 전체 성능과 이미지별 판정 | 평가 폴더의 `metrics.json`, `per_image.csv`, `matches.jsonl` |
| 환경별 성능 | 메타데이터가 있는 평가의 `slices.csv` |
| 검토할 장면 | 평가의 `qualitative/cases.csv`, 비교의 `comparison.csv` |
| 사람이 작성한 원인과 메모 | [검토 기록 작성](docs/wiki/specs/evaluation/qualitative-evaluation.md#검토용-표-만들기)으로 만든 `outputs/fiftyone/notes/<평가 UUID>.csv` |

게시한 `cases.csv`는 MLflow 원본을 가리킨다. 검토 메모는 별도 표에만 쓴다.

전체 평가에는 분할의 모든 이미지가 필요하다.
일부 이미지만 추론하려면 단독 추론에서 `inference.limit`을 지정한다.
[평가 입력 검사](src/eval/inputs.py)는 이미지마다 예측 한 행을 요구한다.
탐지한 객체가 없어도 `"detections": []`를 기록한다.

### 기존 가중치 평가

[모델 목록](configs/eval/models.yaml)에서 `model_id`를 선택한다.
학습 모델에는 해당 실행의 `run.json`과 평가용 체크포인트가 필요하다.
이관한 학습 5건은 `weights/best-epoch-0050.pt`를 쓴다.
파일명의 `0050`은 최고점을 고른 구간의 끝이다.
학습 모델 ID는 `<모델>.<로컬 실행 UUID 앞 8자>.best` 형식이다.
예를 들어 P2는 `yolo9_p2-s.04c4875f.best`다.

아래 명령은 기존 YOLOX-S의 첫 50에폭 최고점을 혼합 v2에서 평가한다.
추론과 평가가 같은 `eval` 실행에 기록된다.

```bash
mkdir -p outputs/mlflow
docker compose up -d mlflow
docker compose run --rm lab python scripts/eval/evaluate.py \
  model_id=yolox-s.ac01bdb4.best dataset=multisource-person-long640-filtered-s2-v1 split=val \
  tracking.description.objective=v2-validation \
  tracking.change_target=finetuning tracking.change_method=vanilla_finetune
```

실행이 끝나면 [실행 폴더](#실행-폴더와-로그)의 `metrics.json`을 연다.
혼합 v2 전체를 평가했다면 `counts.images`는 29,730이다.
`coco.AP50-95`로 종합 성능을 확인한다.
놓친 보행자는 `fixed.fn`과 `fixed.recall`을 함께 본다.
[평가 지표 계산 예시](docs/wiki/GLOSSARY.md#평가-지표)

설정만 확인할 때는 평가 명령 끝에 `--cfg job --resolve`를 붙인다.
MLflow를 쓰지 않을 때는 `tracking.kind=none`을 지정한다.
110 검수용 평가는 `dataset=aihub110-person-100k-long640-filtered-s2-v1`로 바꾼다.
모델을 바꿀 때는 [평가 태그](docs/wiki/specs/tracking/mlflow-tracking-spec.md#73-확장-tags)도 목적에 맞춘다.
같은 검증셋을 쓸 때는 [메타데이터를 고정](docs/wiki/specs/data/metadata-schema.md#비교할-메타데이터-고정)한다.
[기존 예측 재집계](docs/wiki/specs/evaluation/eval-inference-architecture.md#기존-예측-재사용)와
[지표 검증](docs/wiki/specs/evaluation/evaluation-protocol.md#101-회귀-확인) 후 같은 조건의 두 평가를 비교한다.

### 실험 파일 저장과 복원

기본 Compose에서는 MLflow가 게시한 실험 기록을 원본으로 쓴다.
[파일 목록과 해시](src/tracking/run_archive.py)를 확인한 뒤 작업 파일을 상대 링크로 바꾼다.
학습을 재개하면 쓰기 전에 링크를 독립 파일로 바꾼다.

```text
outputs/
├── mlflow/
│   ├── mlflow.db
│   └── artifacts/<experiment_id>/<mlflow_run_id>/artifacts/
├── workspace/detect/<timestamp>/    # 실행 중 파일, 게시 후 링크, 가중치
├── fiftyone/
│   ├── audit/                       # train 검수표와 val 검사 결과
│   ├── val/                         # history.json과 validation.json
│   ├── manual/                      # 수동 검수의 validation.json
│   ├── notes/                       # 직접 만든 평가별 검토 기록
│   └── exports/                     # 선택적 내보내기
└── reports/                         # 색인과 분석 자료
```

이전 설치에서는 실행을 멈춘 뒤 아래 명령을 순서대로 실행한다.
동기화할 때 이전 경로와 일치하는 MLflow 태그만 새 경로로 바꾼다.
실행 당시의 `run.json`과 파라미터는 보존한다.
이관 명령은 이전 `runs`와 `data` 경로에 호환 링크를 남긴다.
기존 파일과 충돌하면 중단한다. 현행 데이터는 [DVC 복구 절차](docs/wiki/specs/data/dvc-tracking.md#복구-순서)를 따른다.

```bash
docker compose up -d --wait mlflow
docker compose run --rm lab python scripts/tracking/migrate_outputs.py
docker compose run --rm lab python scripts/tracking/migrate_outputs.py --apply
docker compose run --rm lab python scripts/tracking/sync_mlflow.py --include-raw --apply
docker compose run --rm lab python scripts/eval/index_runs.py
```

마지막 명령은 MLflow에서 작업 링크를 복원하고 보고서를 갱신한다.
`resume=runs:/<학습 Run ID>`, `run_dir=runs:/<추론 또는 평가 Run ID>`를 지원한다.
비교는 `run_a=runs:/<평가 A ID>`와 `run_b=runs:/<평가 B ID>`를 지정한다.
32자리 MLflow Run ID를 사용한다. 기존 폴더 경로도 지원한다.

**작업 폴더 전체를 삭제하지 않는다.** 가중치, 미전송 파일, 로컬 전용 실행과 수동 메모가 있다.
MLflow DB와 아티팩트, 가중치, 사용 중인 FiftyOne 볼륨을 함께 백업한다.
val 모드에서는 [과거 실행 목록](docs/wiki/specs/tracking/ssot-spec.md#val-검수-복구-순서)도 보존한다.
공유 디스크가 없는 외부 서버나 별도 출력 루트에서는 로컬 파일을 유지한다.

### MLflow에서 실행 찾기

```bash
docker compose up -d mlflow
docker compose run --rm lab python scripts/tracking/sync_mlflow.py
```

두 번째 명령은 변경 예정 건수와 **전체 실행** 주소를 출력한다.
새 실행이 끝나면 터미널에도 해당 Run과 전체 목록의 주소가 나온다.

1. **전체 실행**에서 Run을 연다. `tags.kind = 'compare'`로 비교만 찾을 수 있다.
2. **Overview → Description**에서 **실행 로그**나 **결과물**을 연다.
   로그는 실행 종료 후에 올라간다. 진행 중인 학습은 **Metrics**에서 확인한다.
3. 설명이 접혀 있으면 **Show more**를 누른다.
   비교의 **입력 (A)**와 **입력 (B)**에서 각 평가로 이동한다.
   평가의 **입력**에서 원본 학습을 찾는다. 반대 방향은 **후속**을 따른다.
   기존 예측으로 평가했다면 **입력 (예측)**도 표시된다.

기존 Run에 빠진 파일과 링크는 다음 명령으로 보완한다.
대상은 로컬 실행 UUID와 MLflow Run ID를 대조할 수 있는 실행이다.

```bash
docker compose run --rm lab python scripts/tracking/sync_mlflow.py --apply
```

단독 추론도 기본으로 MLflow에 기록한다.
로컬 전용으로 실행하려면 학습은 `tracking=none`, 추론·평가·비교는 `tracking.kind=none`을 쓴다.
`tracking.log_artifacts=false`면 파일을 올리지 않는다.
평가의 `predictions.json`과 `matches.jsonl`은 기본으로 게시한다. `tracking.log_predictions=false`로 제외하면 FiftyOne에서 가져올 수 없다.
기존 평가에 추가하려면 위 명령에 `--include-raw`를 붙인다.
[기록 범위와 재동기화](docs/wiki/specs/tracking/mlflow-tracking-spec.md#실행-로그와-연관-실행)를 참고한다.

### MLflow 실험 그룹

기본 실험명은 `<작업>_<데이터셋 약칭>`이다. 별도 실험 버전은 붙이지 않는다.
같은 작업과 데이터셋으로 실행하면 같은 그룹에 새 Run이 쌓인다.
학습을 재개할 때는 기존 Run에 이어 쓴다.

| 데이터셋 | 학습 | 독립 평가 | 비교 |
|---|---|---|---|
| 기존 혼합 학습본 | [train_mix-legacy](http://127.0.0.1:5000/#/experiments/9) | — | — |
| 혼합 filtered 2분할 v1 | — | [eval_mix-f1](http://127.0.0.1:5000/#/experiments/10) | [compare_mix-f1](http://127.0.0.1:5000/#/experiments/11) |
| AI Hub 110 filtered 2분할 v1 | — | [eval_110-f1](http://127.0.0.1:5000/#/experiments/12) | [compare_110-f1](http://127.0.0.1:5000/#/experiments/13) |

`eval_110-f1`에서 RF-DETR-S의 50·100에폭 평가를 찾는다.
`compare_110-f1`에서 두 평가의 변화량을 확인한다.
Run Name의 첫 공백 앞은 `outputs/workspace/detect/`의 시각 폴더명이다.
실험 태그 `dataset.name`에서 데이터셋 전체 이름을 확인한다.
연구 목적은 Run 태그 `experiment.objective`에서 찾는다.
모델이나 임계값이 달라도 같은 그룹에 들어간다. 비교 전에 평가 조건을 대조한다.

[자동 명명 규칙과 이전 설치의 이관 절차](docs/wiki/specs/tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)

### 실행 폴더와 로그

[실행별 위치](outputs/reports/index.md#실행별-위치)에서 실행 시각 또는 모델명을 검색한다.
`종류` 열로 학습·추론·평가·비교를 구분한다.

| 찾을 내용 | 같은 행에서 확인할 곳 |
|---|---|
| 실행 폴더와 설정 | 시각을 눌러 `run.json`을 연다. 같은 폴더에서 `log.txt`와 `.hydra/`를 찾는다 |
| MLflow 지표와 결과물 | 링크가 있는 모델명을 누른다. 비교는 A와 B 순서로 표시한다 |
| 수동 검수 | [가공본과 실험 대응표](data/processed/catalog/README.md)에서 같은 이름의 평가 실험과 FiftyOne 검증본을 연다 |
| 자동 검수 | MLflow의 **Overview → Description → FiftyOne**에서 판정을 누른다. [Saved Views](http://127.0.0.1:5151)에서는 `FiftyOne 검색어`로 찾는다 |

val 자동 검수에서는 연결을 마친 실행의 검색어를 [카탈로그](data/processed/catalog/README.md)에서 확인한다.
실행 색인의 검색어는 색인을 생성한 시점의 상태다.
게시 전이거나 서버를 조회하지 못한 실행에는 웹 링크가 없다.
[색인 재생성](#데이터셋별-평가-색인)으로 다시 조회할 수 있다.

게시 후 작업 폴더의 `artifacts/figures/`와 `artifacts/curves/`에서
MLflow의 `figures/`와 `curves/` 원본을 링크로 연다.
학습 가중치는 실행의 `weights/`에 남는다. MLflow에는 기본적으로 가중치를 업로드하지 않는다.
[MLflow에서 확인할 수 있는 항목](docs/wiki/specs/tracking/mlflow-tracking-spec.md#53-artifacts)과
[전체 최고점 복원](docs/wiki/specs/data/dvc-tracking.md#12-100에폭-최고점-복원)을 참고한다.

[outputs·MLflow·FiftyOne에서 같은 실행 찾기](docs/wiki/specs/tracking/experiment-classification-log-design.md#7-outputs와-mlflow-fiftyone에서-실행-찾기) · [재평가 전 저장 현황](docs/wiki/records/experiments/baseline-evaluation-report.md#재평가-전-저장-현황)

기본 평가는 [혼합 검증본](http://127.0.0.1:5151/datasets/eval_mix-f1)을 사용한다.
110 전용 평가는 [110 검증본](http://127.0.0.1:5151/datasets/eval_110-f1)에서 확인한다.
평가 결과는 각 데이터셋의 **Saved Views**에 들어간다.

모든 실행을 `outputs/workspace/<task>/YYYY-MM-DD-HH-MM-SS-ffffff/`에 둔다.
`Asia/Seoul`의 시작 시각을 사용하고, 같은 경로가 있으면 다음 마이크로초를 확보한다.
과거 기록에는 초까지만 있어 `000000`을 붙이고 `time_precision=seconds`로 표시했다.
기본 실험명은 `<작업>_<데이터셋 약칭>`이다. `experiment_name`으로 직접 지정할 수 있다.
이전 실험명은 `run.json`에서 확인한다. MLflow에서 같은 실행을 찾을 때는 `mlflow.run_id`를 사용한다.

| 실행 종류 | 저장 내용 |
|---|---|
| `train` | `progress.json`에 에폭당 한 줄의 JSON으로 `train_*`와 실제 검증 에폭의 `val_*`를 기록한다. 가중치는 `weights/`에 둔다. |
| `eval` | `metrics.json` 한 개와 `predictions.json`, `matches.jsonl`, 이미지·조건별 CSV와 그래프를 저장한다. |
| `infer` | `predictions.json`에 예측을 저장한다. 이 예측을 평가할 때는 새 실행을 만들고 `source_prediction_run_id`를 남긴다. |
| `compare` | 두 평가를 참조한다. `metrics.json`은 전체 지표, `comparison.csv`는 이미지별 변화를 담는다. |
| `smoke` | 검증용 학습 실행으로 분류한다. MLflow에 등록하지 않는다. |

설정은 `.hydra/`, 상태·출처는 `run.json`, 실행 로그는 `log.txt`에서 읽는다.
`kind`는 실행의 목적이고 `splits`는 실제 데이터 분할이다. 학습 중 검증을 위한 별도 실행은 없다.
학습 재개는 원래 실행과 ID를 유지한다. 실행 목록 `experiments.csv`는 자동 갱신하고
`EXPERIMENTS.md`는 연구자가 직접 편집한다.

[실행 목록](outputs/workspace/detect/experiments.csv) · [실험 기록](outputs/workspace/detect/EXPERIMENTS.md) · [평가 보고서](docs/wiki/records/experiments/baseline-evaluation-report.md)

예를 들어 YOLOX-S의 [실행 정보](outputs/workspace/detect/2026-12-08-15-11-23-000000/run.json)에서
학습 데이터 버전과 재개 이력을 확인할 수 있다.

### 학습에서 평가와 비교까지 추적하기

[통합 실험 색인](outputs/reports/lineage.md)에서 학습 모델과 시작 시각을 찾는다.
학습 아래 표에서 가중치와 평가 데이터 분할을 확인하고 비교 열의 A 또는 B를 누르면
두 평가와 비교 결과를 함께 볼 수 있다. 시각 링크는 해당 실행의 `run.json`을 연다.
비교 번호는 색인 안에서만 사용한다. 실행을 인용할 때는 UUID를 사용한다.

평가의 `source_run_id`와 비교의 `eval_a`, `eval_b`를 실행 목록의 `run_id`에 연결한다.
학습을 특정할 수 없는 평가는 사전 학습 가중치와 함께 별도로 표시한다.
실행을 저장하거나 아래 색인 복원 명령을 실행하면 자동으로 갱신된다.
수동 메모는 [실험 기록](outputs/workspace/detect/EXPERIMENTS.md)에 남긴다.

### 데이터셋별 평가 색인

[전체 색인](outputs/reports/index.md)에서 평가 또는 비교 실행이 있는 데이터셋을 고른다.
검출 실행의 `run.json`을 저장할 때 `experiments.csv`와 함께 자동 갱신한다.
원본 실행과 수동 문서 `EXPERIMENTS.md`는 그대로 둔다.

| `outputs/reports/` 아래 경로 | 내용 |
|---|---|
| `<dataset>/summary.csv` | 반복 실행과 실패를 포함한 평가 이력, 가중치 해시, 평가 조건, 지연 시간, 실행 경로 |
| `<dataset>/leaderboard.md` | 데이터 버전, 분할, 정답 및 평가 조건별로 mAP@50이 높은 순서 |
| `<dataset>/metadata.md` | 출처·시간대·날씨별 AP50과 전체 대비 차이, 정밀도, 재현율, 오검출과 미검출, 검수 사례 링크 |
| `<dataset>/comparison.md` | 완료된 비교 실행의 AP50, AP50–95, 정밀도와 재현율 변화(%p), 오검출과 미검출 변화(건) |
| `cross-dataset/generalization.csv` | 같은 모델 ID, 가중치 해시, 분할명과 평가 조건별 AP50, AP50–95 및 실행명 |

CSV에서 AP와 재현율은 0~1 단위다. 데이터셋 간 표에는 버전별로 가장 최근에 완료된
유효한 평가를 싣는다. 가중치나 평가 조건의 출처가 부족하면 이 표에서 제외한다.
진행 중이거나 실패·무효 처리된 실행은 순위에서 제외한다.
`report_status=unavailable`은 지표 파일이 없거나 검증에 실패한 경우다.
자동 생성 폴더의 `.auto-index`는 유지한다. 이 표시가 없는 기존 비어 있지 않은 데이터셋 폴더는 건너뛴다.

[색인 복원](docs/wiki/specs/tracking/ssot-spec.md#4-색인과-보고서-재생성)은 먼저 MLflow 서버에서 게시 목록을 조회한다.
프로젝트 루트에서 서버가 준비된 뒤 실행한다. 추론은 다시 실행하지 않는다.

```bash
docker compose up -d --wait mlflow
docker compose run --rm lab python scripts/eval/index_runs.py
```

## 두 평가 실행 비교

[실행 목록](outputs/workspace/detect/experiments.csv)에서 같은 분할로 평가를 완료한 `kind=eval` 두 건을 고른다.
기준 모델을 A, 비교할 모델을 B로 둔다.
아래 명령에 각 실행의 `run_name`을 입력한다.
두 실행 모두 혼합 v2의 val을 사용했을 때의 예시다.
MLflow에 기록하려면 `docker compose up -d mlflow`로 서버를 먼저 시작한다.

```bash
read -r -p '기준 평가의 run_name: ' name_a
read -r -p '비교 평가의 run_name: ' name_b
RUN_A="outputs/workspace/detect/$name_a"
RUN_B="outputs/workspace/detect/$name_b"
docker compose run --rm lab python scripts/eval/compare_models.py \
  run_a="$RUN_A" run_b="$RUN_B" \
  dataset.ref=multisource-person-long640-filtered-s2-v1 dataset.split=val \
  comparison.max_improved=10 comparison.max_degraded=10
```

[비교 설정](configs/eval/compare.yaml)은 전체 AP50–95와 이미지별 F1을 구분한다.
변화량은 B에서 A를 뺀 값이다.
예를 들어 미검출이 10개에서 7개로 줄면 ΔFN은 −3개다.
정답 상자가 없는 장면은 오검출(FP)이 줄면 개선으로 분류한다.
기존 예측을 읽어 결과를 `outputs/workspace/detect/<timestamp>/`에 `kind=compare`로 저장한다.
`metrics.json`에서 전체 지표를, `comparison.csv`에서 이미지별 판정과 새로 찾거나 놓친 정답 ID를 읽는다.
MLflow에는 변화량, 두 평가 링크와 비교 결과표가 남는다. 로컬만 쓰려면 `tracking.kind=none`을 지정한다.

110 검수에는 두 입력을 모두 110 v2로 평가하고 `dataset.ref=aihub110-person-100k-long640-filtered-s2-v1`을 지정한다.
val 자동 검수는 비교 Run에서 순위가 있는 개선·악화 사례를 가져온다. 비교 뷰의 점수는 B − A다.
두 평가 폴더와 원본 체크포인트가 필요하다. [검증 조건](docs/wiki/specs/evaluation/evaluation-protocol.md#10-비교-규칙)을 참고한다.

## FiftyOne에서 가공 데이터셋 살펴보기

루트 `.env`의 `COMPOSE_FILE`에서 검수 모드를 선택한다.
아래 추가 파일은 `docker/compose.yaml` 뒤에 `:`으로 연결한다.

| 목적 | 추가 파일 | `/state`에 연결하는 볼륨 |
|---|---|---|
| [새 val 평가와 비교를 자동으로 확인](#val-평가와-비교-자동-연결) | `docker/compose.fiftyone-val.yaml` | `fiftyone-manual-state` |
| [두 검증본을 직접 등록하고 자동 동기화 중지](#검증본만-수동으로-연결) | `docker/compose.fiftyone-manual.yaml` | `fiftyone-manual-state` |
| [전체 가공본과 기존 110 학습 라벨 검수](#전체-가공본-자동-검수) | 없음 | `fiftyone-state` |

표에는 Compose 설정에 쓰는 볼륨 이름을 적었다.
백업 전에 `docker compose --profile review config`에서
`fiftyone`의 `/state`와 최상위 `volumes`의 실제 `name`을 확인한다.
val과 수동 모드를 전환해도 등록된 태그와 뷰는 남는다.
전체 가공본 모드의 검수 이력은 별도로 보관한다.

### val 평가와 비교 자동 연결

루트 `.env`에서 [val 설정](docker/compose.fiftyone-val.yaml)을 선택한다.

```dotenv
COMPOSE_FILE=docker/compose.yaml:docker/compose.fiftyone-val.yaml
```

프로젝트 루트에서 한 번 시작한다. 첫 설치에서는 색인 폴더도 만든다.

```bash
docker compose run --rm --no-deps lab mkdir -p outputs/fiftyone/val outputs/workspace/detect outputs/reports data/processed/catalog
docker compose up -d --build fiftyone
docker compose logs --tail=30 fiftyone
```

앱 시작 시 MLflow를 조회한다. 이후에는 동기화가 끝날 때마다 기본 15초를 기다린다.
평가와 비교는 실행을 마치고 MLflow에 결과 파일까지 게시한 뒤에 가져온다.
새 데이터셋의 첫 등록에는 이미지 크기와 정답을 확인하는 시간이 더 필요하다.
이후 평가나 비교를 연결할 때 앱을 재시작할 필요가 없다.

| 원하는 작업 | 확인 방법 |
|---|---|
| 기존 이미지와 정답 확인 | [eval_mix-f1](http://127.0.0.1:5151/datasets/eval_mix-f1) 또는 [eval_110-f1](http://127.0.0.1:5151/datasets/eval_110-f1)을 연다 |
| 과거 실행 하나만 등록 | MLflow에서 해당 Run의 **Tags**에 키 `fiftyone.review`, 값 `true`를 추가한다. 평가와 비교는 각각 선택한다 |
| 새 모델의 평가 확인 | 같은 검증본의 [모델 그룹](docs/wiki/specs/evaluation/qualitative-evaluation.md#모델별-라벨과-오류-필터)과 **Saved Views**를 연다 |
| 새 데이터셋의 평가 확인 | 첫 적격 실행을 가져오면 검증본이 생긴다. [카탈로그](data/processed/catalog/README.md)에서 UID와 [화면 이름](docs/wiki/specs/data/dataset-identity.md#64-실행-인덱스와-검수-등록)을 확인한다 |
| 새 비교 확인 | 비교 Run의 **Description → FiftyOne**에서 개선·악화 사례를 연다. 선택하지 않은 과거 모델의 예측은 제외한다 |
| 연결 상태 확인 | MLflow Run의 [`fiftyone.status`](docs/wiki/specs/tracking/mlflow-tracking-spec.md#fiftyone-연결-상태)를 확인한다. `linked`이면 설명에서 저장 뷰를 연다 |

이 모드는 [검증된 전체 가공본](data/registry/datasets.yaml)의 `val`만 사용한다.
등록한 `metadata.yaml`이 `image_root: data/raw`를 지정하면 원본 경로를 읽는다.
그 외에는 가공본의 `images/` 또는 공유 이미지 링크를 따른다.
기본 판정 조건은 신뢰도 0.25, IoU 0.50이다.
[평가 파일과 비교 조건](docs/wiki/specs/evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)을 확인한다.
비교를 생성하려면 [비교 작업](#두-평가-실행-비교)을 실행한다.

첫 조회에 성공하면 완료된 평가·비교 ID를 `outputs/fiftyone/val/history.json`에 고정한다.
복구할 때는 [검수 볼륨과 이 파일](docs/wiki/specs/tracking/ssot-spec.md#val-검수-복구-순서)을 앱 시작 전에 함께 복원한다.
같은 폴더의 `validation.json`은 등록본과 저장 뷰에서 다시 만드는 목록이다.
등록 후 선택 태그를 제거해도 이미 가져온 결과는 유지한다.
전체 가공본 모드의 `REVIEW_RUNS`는 val 모드에 적용하지 않는다.

### 검증본만 수동으로 연결

`.env`에서 다음 두 파일을 함께 선택한다. 가공본 이름은 [등록 목록](data/registry/datasets.yaml)과 맞춘다.

```dotenv
COMPOSE_FILE=docker/compose.yaml:docker/compose.fiftyone-manual.yaml
MIX_VAL_DATASET=multisource-person-long640-filtered-s2-v1
AIHUB110_VAL_DATASET=aihub110-person-100k-long640-filtered-s2-v1
```

[수동 설정](docker/compose.fiftyone-manual.yaml)은 val 모드와 같은 `fiftyone-manual-state`를 사용한다.
이미 등록한 결과는 남는다. 새 평가와 비교는 동기화하지 않는다.
수동 모드는 지정한 두 가공본의 이미지만 연결한다.
다른 검증본의 이미지를 보려면 val 모드로 돌아간다.
전체 가공본 모드의 볼륨 `fiftyone-state`는 유지한다.

두 가공본의 `images/`를 준비하고 앱을 시작한다.

```bash
docker compose up -d --build --wait fiftyone
```

[앱](http://127.0.0.1:5151)이 열리면 기존 검증본이 있는지 확인한다.
처음 설치한 빈 DB라면 [최초 등록](#빈-검수-db에-처음-등록하기)으로 이동한다.

#### 기존 검증본을 수동 모드로 열기

기존 검증본은 앱에서 바로 연다. 아래 명령은 카탈로그만 갱신한다.
각 가공본의 `annotations/val.json`과 `data/processed/raw/metadata/<가공본>/`이 필요하다.

```bash
set -o pipefail
docker compose exec -T fiftyone python -c "$(cat scripts/review/import_validation.py)" --catalog | \
  docker compose run --rm --no-deps -T lab python -m data.catalog --fiftyone-val
```

[카탈로그](data/processed/catalog/README.md)에서 두 검증본을 확인한다.
이미 등록돼 있으면 여기서 마친다. `--catalog`는 이미지를 다시 가져오지 않는다.

> [!warning] 자동 검수 이력이 있으면 최초 등록 명령을 다시 실행하지 않는다.
> [등록 도구](scripts/review/import_validation.py)는 `dataset.info` 전체를 비교한다.
> 자동 검수에서 추가한 `evaluations`, `comparisons`, `review_filters`가 있으면
> 같은 입력도 `Keeping existing dataset with different inputs` 오류로 중단될 수 있다.
> 기존 등록본을 삭제하지 않는다. 누락된 이력은 [검수 백업](docs/wiki/specs/tracking/ssot-spec.md#val-검수-복구-순서)을 확인한다.

#### 빈 검수 DB에 처음 등록하기

수동 모드로 앱을 시작한 뒤 실행한다.
두 가공본의 `manifest.csv`, `annotations/val.json`과
`data/processed/raw/metadata/<가공본>/`이 필요하다.

```bash
set -o pipefail
docker compose run --rm --no-deps -T lab python scripts/review/validation_rows.py | \
  docker compose exec -T fiftyone python -c "$(cat scripts/review/import_validation.py)" | \
  docker compose run --rm --no-deps -T lab python -m data.catalog --fiftyone-val
```

이름은 MLflow의 [기본 평가 실험명](src/tracking/layout.py)을 따른다.
[eval_mix-f1](http://127.0.0.1:5151/datasets/eval_mix-f1)과
[eval_110-f1](http://127.0.0.1:5151/datasets/eval_110-f1)에서
`val` 이미지와 `ground_truth`, 이미지·객체 메타데이터를 확인한다.
모델 예측과 평가·비교 결과는 가져오지 않는다.
[카탈로그](data/processed/catalog/README.md)에서 원본 파일과 MLflow 실험을 연다.
검수 목록만 다시 읽는 명령은 카탈로그 끝에 있다.

### 전체 가공본 자동 검수

아래 절차와 AI Hub 110 검수 화면은 `.env`에서 `COMPOSE_FILE=docker/compose.yaml`을 선택할 때 적용한다.

아래 110 검수 서비스를 시작하면 같은 앱이 `data/processed/raw`만
탐색한다. 각 폴더의 `metadata.yaml`,
`manifest.csv`, COCO `annotations/{train,val,test}.json`을 읽는다.
이미지는 복사하지 않는다. 원본 해상도는 축소 전 데이터셋을 선택해 확인한다.

1. 원격 접속 시 5151 포트를 전달하고 [앱](http://localhost:5151)을 연다.
2. 메뉴에서 실제 폴더 이름을 고른다. 이전 주소는 새 이름으로 바꾼다.
   101의 별도 검수 이력은 폴더 이름 뒤에 `-history-person`이 붙는다.
   [등록 목록](data/registry/datasets.yaml)의 `previous_name`과 `registration_id`로 대조한다.
   처음에는 등록에 시간이 걸린다. 새로고침하거나 `docker compose logs -f fiftyone`에서
   `Catalog ready`와 `Catalog skipped`를 확인한다.
3. Saved Views에서 분할을 선택하고 사이드바에서 `camera`, `weather`,
   `num_persons` 등을 필터링한다. `ground_truth`로 사람 상자를 확인한다.
4. 검수한 이미지에 샘플 태그 `reviewed`를 붙이면 `review-unreviewed` 보기에서 제외된다.
   태그는 데이터셋별로 저장된다. 검수는 `review-`, 탐색은 `eda-`로 검색한다.
   `review-needs-fix`는 `needs_fix` 태그를, `eda-background`는 사람이 없는 이미지를 보여준다.
   110 전용 640 v2와 v3는 각 버전의 검수 서비스를 처음 실행할 때 등록된다.

한 차례 등록을 마치면 5분 뒤 다시 탐색한다. 기존 데이터셋과 태그를 보존하므로
입력을 바꿀 때는 새 버전 폴더로 내보낸다.

이미지 주소는 `/data/processed/raw/<실제 폴더>/images/<파일명>`이다.
101은 검수 컨테이너에서만 원본을 읽기 전용으로 연결한다.
새 환경에서 101을 복원한 뒤 빈 마운트 지점이 없으면 서비스 시작 전에 준비한다.

```bash
docker compose run --rm lab mkdir -p data/processed/raw/aihub101-person-s2-location-v1/images data/processed/raw/aihub101-person-s3-location-v1/images
```

## AI Hub 110 검수 화면

이 절은 전체 가공본 모드의 학습 라벨 검수용이다.
현재 검증본에서 모델을 대조하려면 [val 자동 연결](#val-평가와-비교-자동-연결)을 사용한다.

### 보정된 v3 확인

[110 v3 복원과 생성](docs/wiki/specs/data/dvc-tracking.md#110-학습-라벨-보정-v3) 후 검수 서비스를 전환한다.

```bash
REVIEW_DATASET=aihub110-person-100k-long640-reviewed-s2-v2 docker compose up -d fiftyone
```

[FiftyOne v3](http://127.0.0.1:5151/datasets/aihub110-person-100k-long640-reviewed-s2-v2)에서
저장 뷰 `review-corrected`를 열면 보정된 학습 이미지 12장이 보인다.
추가 박스는 `ground_truth`에 포함된다. 이미지 66527에는 264954를 제외하고 275375를 넣었다.
`candidates`와 `added_v1`은 v2 검수 화면에서 확인한다.
학습에 적용하려면 `data=full/aihub110-person/100k-long640-reviewed-s2/v2`를 쓴다.
기존 검수 이름의 v3와 검수 반영 2분할 구성의 릴리스 번호는 서로 다르다.

### 기존 v2 검수 이력

`aihub110-person-100k-long640-s3-v1`의 이미지와 `aihub110-person-100k-long640-filtered-s2-v1`의 train·val 라벨을 연결한다.
검수 기록은 `outputs/fiftyone/audit/train/detect-person-110-100k-640/train-review-v1/`의
`groups.csv`, `reviewed.csv`, `delta.csv`를 사용한다.

```bash
docker compose up -d --build fiftyone
docker compose logs -f fiftyone
```

`fiftyone` 컨테이너가 [검수 앱](scripts/review/fiftyone/app.py)을 실행한다.
`Ctrl+C`로 로그 확인을 끝내도 백그라운드 서비스는 계속 실행된다.

첫 등록이 끝나면 [FiftyOne](http://127.0.0.1:5151/datasets/aihub110-person-100k-long640-filtered-s2-v1)을 연다.
저장된 보기에서 `train`, `val`로 분할을 선택한다.
`review-pending-4`는 검수 번호 477, 494, 535, 550의 미보정 사례를 모은다.
`review-added-v1`은 1차 보정 12장, `review-votes-4plus`는 4개 이상 모델이 동의한 후보를 보여준다.

- `ground_truth`는 원본 COCO 사람 박스다.
- `candidates`는 학습 이미지에서 기존 라벨과 겹치지 않은 모델 예측을 통합한 검수 후보이다.
- `added_v1`은 1차 검수에서 추가한 박스만 표시한다.

`docker compose stop fiftyone`으로 종료한다. 원본 파일은 읽기 전용이며 검수 태그와
가져온 라벨은 Docker 볼륨 `fiftyone-state`에 남는다. 재시작하면 저장된 데이터를 다시 연다.
입력 폴더가 없으면 서비스가 시작되지 않는다. Docker가 빈 폴더를 대신 만들지 않는다.

v2는 COCO 분할 파일, 검수 CSV 3개와 선택적 제외표 `removed.csv`, 예상 건수의 해시를 기록한다.
v3는 보정이 끝난 COCO 분할 파일과 예상 건수만 검사한다.
재시작할 때 해시나 건수가 다르면 App을 띄우지 않고 멈춘다. 검수 태그와 수정이 지워지므로 자동으로 다시 만들지 않는다.

> [!warning] 기존 검수 등록 ID가 있는 릴리스는 재생성을 차단한다.
> 누락된 등록본은 검수 DB 백업에서 복원한다.
> `--preserve-existing`은 기존 검수본의 자동 보강과 결과 가져오기를 건너뛴다.

### 데이터 버전과 모델 판정

기본 `REVIEW_DATASET`은 `aihub110-person-100k-long640-filtered-s2-v1`이다.
기존 검수 이름은 `detect-person-110-100k-640-2split-v2`다.
train 70,000장과 val 27,389장을 표시한다.
2026-12-20에 이전 3분할 DB를 활성 목록에서 제거했다. 이관용 백업은 삭제했다.
기존 검수표는 train 라벨 해시가 일치할 때만 연결한다.
해당 버전의 로컬 평가가 없어도 정답을 열 수 있다.

### MLflow에서 게시한 지표와 사례 확인

아래의 폴더명 링크와 `REVIEW_RUNS`는 전체 가공본 모드에서 사용한다.
[val 모드](#val-평가와-비교-자동-연결)에서는 `fiftyone.status=linked`인 Run의 설명에서 화면을 연다.

기존 설치는 프로젝트 루트에서 `docker compose up -d fiftyone`으로 변경된 설정을 한 번 적용한다.
이미 열려 있던 브라우저 탭은 새로고침한다.
이후 FiftyOne은 완료된 평가와 비교의 게시 파일을 확인해 가져온다.
학습 중 검증은 독립 평가 Run을 만들지 않는다. [별도 평가](configs/eval/evaluate.yaml)를 실행한다.

1. MLflow Run의 **Overview → Description → FiftyOne**에서 판정이나 사례를 누른다.
   FiftyOne에서 직접 찾을 때는 평가한 데이터셋을 열고 **Saved Views**에 모델과 체크포인트를 입력한다.
2. 이미지 목록과 확대 화면 상단에서 **mAP · F1**을 누른다.
   전체 분할의 mAP 50–95, AP50, F1, Precision, Recall과 TP·FP·FN 상자 수가 보인다.
   비교 뷰는 각 지표의 차이(B − A)를 표시한다. 화면의 이미지 필터는 이 값을 바꾸지 않는다.
3. **검수 사례**에서 다른 판정이나 사례 유형으로 이동한다.
   [110 미검출 다수](http://127.0.0.1:5151/datasets/aihub110-person-100k-long640-filtered-s2-v1?view=rfdetr-s-epoch100-fn-heavy)와
   [혼합 배경 오검출](http://127.0.0.1:5151/datasets/multisource-person-long640-filtered-s2-v1?view=rfdetr-s-epoch100-negative-fp)은 같은 100에폭 체크포인트의 서로 다른 평가다.
4. **MLflow ↗**를 누르면 해당 평가 또는 비교 Run이 새 탭에서 열린다.
   창이 좁으면 **⌄ (More items)**에 들어간다. 일반 검수 뷰에서는 버튼이 비활성화된다.

기본 조회 간격은 15초다. `.env`의 `REVIEW_SYNC_SECONDS`로 바꾼다.
대용량 예측을 처음 가져올 때는 별도의 처리 시간이 걸린다.
진행 상황은 `docker compose logs -f fiftyone`에서 Run ID로 확인한다.
데이터셋 폴더를 찾는 5분 주기와 평가를 가져오는 주기는 별개다.

- [등록된 데이터셋](data/registry/datasets.yaml)의 전체 `val` 또는 `test` 분할을 대조한다.
  릴리스, 정답 해시, 이미지 수와 경로가 맞아야 한다. 고정 판정은 conf 0.25, IoU 0.50을 사용한다.
- `REVIEW_DATASET`은 110 학습 검수본을 선택한다. 다른 데이터셋의 평가도 연결된다.
  `REVIEW_RUNS`는 가져올 평가의 MLflow Run ID, UUID 또는 실행 폴더명을 쉼표로 구분한다.
  비우면 조건에 맞는 평가를 모두 가져온다. 비교에는 양쪽 평가가 필요하다.
- `outputs/mlflow/artifacts`를 읽기 전용으로 연결한다.
  `predictions.json`, `matches.jsonl`, `metrics.json`이 필요하다.
  `pred_<UUID 앞 8자>`에는 TP·FP, `eval_<UUID 앞 8자>_fn`에는 놓친 정답이 들어간다.
- [모델별 라벨과 오류 필터](docs/wiki/specs/evaluation/qualitative-evaluation.md#모델별-라벨과-오류-필터)에서
  모델·체크포인트별 예측과 미검출을 구분한다. 전체 모델 ID는 **mAP · F1**에서 확인한다.
  `per_image.csv`의 이미지별 TP·FP·FN 개수와 장면·상자 속성을 함께 필터링한다.
- [정성 사례](docs/wiki/specs/evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)는 `qualitative/cases.csv`의 순서를 따른다.
  선별을 꺼도 전체·TP·FP·FN 뷰는 생성된다. 비교는 `comparison.csv`에서 순위가 있는 방향만 보여 준다.

| 검색어 | 실제 뷰 예시 |
|---|---|
| `rfdetr-s · epoch50` | [전체 평가](http://127.0.0.1:5151/datasets/aihub110-person-100k-long640-filtered-s2-v1?view=rfdetr-s-epoch50-all) · [오검출](http://127.0.0.1:5151/datasets/aihub110-person-100k-long640-filtered-s2-v1?view=rfdetr-s-epoch50-fp) · [미검출](http://127.0.0.1:5151/datasets/aihub110-person-100k-long640-filtered-s2-v1?view=rfdetr-s-epoch50-fn) |
| `rfdetr-s · epoch50 vs epoch100` | [개선 사례](http://127.0.0.1:5151/datasets/aihub110-person-100k-long640-filtered-s2-v1?view=rfdetr-s-epoch50-vs-epoch100-improved) · [악화 사례](http://127.0.0.1:5151/datasets/aihub110-person-100k-long640-filtered-s2-v1?view=rfdetr-s-epoch50-vs-epoch100-degraded) |

이름이 겹치면 새 실행의 뷰에 Run ID 앞 8자를 붙인다.
[저장 뷰 설명](docs/wiki/specs/evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)에서 MLflow 원본 주소와 실행 시각을 확인한다.
이전 시각 기반 북마크는 새 주소로 바꾼다.
접속 주소를 바꾸려면 루트 `.env`의 `FIFTYONE_PUBLIC_URL`과 `MLFLOW_PUBLIC_URL`을 설정한다.
`docker compose up -d fiftyone`으로 반영한다.

전체 가공본 모드의 DB는 `fiftyone-state` 볼륨에 유지한다. 별도 내보내기가 필요할 때만 `outputs/fiftyone/exports/`을 사용한다.

## 추론용 모델 내보내기

[Export CLI](scripts/export/export_model.py)는 기본적으로 예상 경로와 원본 SHA-256만 표시한다.
아래 예시는 같은 YOLOX-S를 모델 ID와 MLflow 버전으로 각각 조회한다.

```bash
# 로컬 모델 ID로 미리보기
docker compose run --rm lab python scripts/export/export_model.py model_id=yolox-s.ac01bdb4.best

# MLflow의 person-detector 버전 1로 미리보기
docker compose run --rm lab python scripts/export/export_model.py version=1

# 검증을 통과하면 추론용 .pt 한 개 저장
docker compose run --rm lab python scripts/export/export_model.py model_id=yolox-s.ac01bdb4.best dry_run=false
```

- `model_id`, `version`, `alias` 중 하나를 지정한다. 로컬 ID는 MLflow 서버 없이 사용할 수 있다.
- `version`과 `alias`는 실행 중인 MLflow에서 조회한 뒤 [로컬 목록](configs/eval/models.yaml)의 학습 모델과 대조한다.
  `champion`은 아직 지정하지 않았다. 외부 사전학습 가중치는 내보내기 대상에서 제외한다.
- 저장 예시는 `outputs/models/detect-person-all-640_finetuned_yolox-s_40ep_bs16.pt`다.
  `variant=aug-mixup`으로 변형을 표기하거나 `include_batch=false`로 배치를 생략할 수 있다.
- `dry_run=false`일 때만 출력 디렉터리를 만든다. 기존 파일은 덮어쓰지 않는다.
- 기본 검증 입력은 혼합 v2의 val 이미지 3장이다. 직접 고를 때는 `'verification.images=[/app/example.jpg]'`처럼 지정한다.
  출력 폴더는 `output_dir`, 검증 장치는 `device`로 지정한다. 기본 장치는 CPU다.

[검증 절차](docs/wiki/specs/evaluation/eval-inference-architecture.md#추론용-모델-내보내기)는 원본과 내보낸 파일의 텐서와 검출 결과를 대조한다.
내보낸 파일은 LibreYOLO 추론용이다. 원본 학습은 실행의 `weights/last.pt`로 재개한다.
내보내기 명령은 Registry에 새 버전을 등록하거나 서버를 시작하지 않는다.

## DVC 데이터 관리

DVC는 가공 데이터, 학습용 YAML과 가중치 17개를 추적한다.
외부 원본 4개는 `weights/`에 있다. 각 학습 실행의 `weights/`에 최고점과 종료본을 한 쌍씩 둔다.

| 파일 | 용도 |
|---|---|
| `best-epoch-0050.pt` 5개 | [평가 레지스트리](configs/eval/models.yaml)가 지정한 첫 50에폭 중 최고점 |
| `last-epoch-0050.pt` 5개 | 50에폭 종료 당시 학습 상태 |
| `best-epoch-0100.pt` 3개 | 연장 후 최고점이 바뀐 YOLOX-S, YOLO9-P2-S, YOLO9-S 보존본 |

D-FINE-S와 RF-DETR-S의 전체 최고점은 기존 50에폭 구간 최고점과 같다.

[가중치 복원 명령](docs/wiki/specs/data/dvc-tracking.md#2-명령)은 로컬 DVC 캐시를 사용한다.
원격 저장소는 설정하지 않았다. 실제 가중치와 캐시가 같은 디스크에 있다.
학습 모델을 평가할 때는 해당 학습의 `run.json`도 필요하다. 실행 기록은 DVC 추적 범위에서 제외한다.
원본 이미지는 `RAW_DATA_DIR`에 연결한다.

포인터는 추적 대상 옆에 둔다.
추적 파일이 바뀌면 해당 경로에 `dvc add`를 다시 실행한다.

```bash
docker compose run --rm lab dvc status
docker compose run --rm lab dvc status weights/LibreYOLOXs.pt.dvc
```

Git에는 `.dvc` 포인터와 DVC 설정을 기록한다.
팀 저장소를 DVC 원격으로 설정한 뒤 `dvc push`로 업로드한다.
다른 환경에서는 같은 Git 버전에서 `dvc pull`로 복원한다.
새 포인터를 등록하려면 [DVC 명령](docs/wiki/specs/data/dvc-tracking.md#2-명령)을 따른다.

## 문제 해결

| 증상 | 확인할 내용 |
|---|---|
| Compose가 `RAW_DATA_DIR` 오류로 멈춘다 | [환경 구성](#환경-구성)에서 `.env`의 절대 경로를 확인한다 |
| 학습이 데이터 검사에서 멈춘다 | `log.txt`에서 실패한 경로를 찾는다. `configs/data/`의 YAML 이름과 [원본 링크](#원본-데이터-연결)를 대조한다 |
| MLflow를 켰는데 학습 폴더가 생기지 않는다 | `docker compose logs mlflow`로 [시작 전 서버 확인](docs/wiki/specs/training/training-logging-design.md#신규-학습의-서버-확인) 실패 원인을 찾는다 |
| 기존 예측으로 평가할 때 행이 누락됐다고 나온다 | `inference.limit`을 확인한다. 전체 분할을 다시 추론해 [평가 입력 조건](docs/wiki/specs/evaluation/quantitative-evaluation.md#2-평가-자료를-확인한다)을 맞춘다 |
| 두 평가를 비교할 수 없다 | 두 `run.json`의 데이터 버전, 분할과 `protocol`을 [비교 규칙](docs/wiki/specs/evaluation/evaluation-protocol.md#10-비교-규칙)과 대조한다 |

### 이전 설정과의 호환성

데이터 검증, 추론, 평가, 모델 비교에서는 검수용 JPG를 생성하지 않는다.
`sample_count`, `seed`(데이터 검증), `visualize.*`(추론) 옵션은 없다.
이미지 디코딩, 중복 검사, 평가 지표와 성능 곡선은 유지한다.
평가 사례는 `qualitative/cases.csv`에, 모델 간 개선·저하 사례는 `comparison.csv`에 기록한다.
이전 파일 형식과의 호환을 위해 `image_path`는 빈 값으로, 검증 보고서의 `samples`는 빈 목록으로 둔다.
데이터 검증에서 `overwrite=true`를 쓰면 이번에 생성한 결과 파일만 교체한다.

## 이전 기록 복구

2026-12-20에 가중치를 DVC 캐시에서 복원해 검증한 뒤 이관용 백업 5개를 삭제했다.
이전 MLflow 실험과 이전 FiftyOne DB는 이 백업에서 복원할 수 없다.
기존 3분할 실험의 집계값은 [평가 보고서](docs/wiki/records/experiments/baseline-evaluation-report.md#기존-3분할-실험)에 남아 있다.

## 코드 배치

- `configs/`에 실행 설정을 둔다.
- `scripts/`에서 명령 인자와 설정을 읽는다. 로그와 프로세스도 여기서 설정한다.
- `src/`에 처리 로직을 둔다. 함수는 일반 Python 값을 받는다.
- [`src/tracking/`](src/tracking/)에서 실행 폴더와 출처, MLflow 기록을 관리한다.
  [tracking.session](src/tracking/session.py)이 실행 상태와 `log.txt`를 관리한다.
  MLflow 기록에는 `tracking.train`과 `tracking.eval`을 쓴다. [실행 종료 처리](src/tracking/mlflow_views.py)가 로그와 연관 링크를 추가한다.
  서버 연결과 모델 등록은 `tracking.common`을 공유한다.
- `tests/src/`에서 처리 결과를 검사한다. `tests/scripts/`에서 명령과 설정을 검사한다.

여러 모듈이 필요한 작업은 아래 함수로 실행한다.
다른 실행 파일의 `main()`을 호출하지 않는다.

| 작업 | 호출할 함수 |
|---|---|
| 전처리 | [workflows.preparation](src/workflows/preparation.py)의 단계별 함수 |
| 학습 시작과 재개 | [train.pipeline.run_training](src/train/pipeline.py) |
| 단독 추론과 평가 | [workflows.detection](src/workflows/detection.py)의 `run_inference_job`, `run_evaluation_job` |
| 평가 결과 비교 | [eval.comparison.compare_runs](src/eval/comparison.py) |
| 추론용 모델 내보내기 | [workflows.export.run_export](src/workflows/export.py) |

[학습 재개](src/train/resume.py)는 저장된 설정과 체크포인트를 확인한다.
[가중치 관리](src/train/weights.py)는 이전 경로를 해석하고 기준 가중치를 보존한다.

### 설정 파일

| 경로 | 내용 |
|---|---|
| `configs/common.yaml` | 공통 Hydra와 로그 설정 |
| [`configs/detection.yaml`](configs/detection.yaml) | 추론과 평가의 공통 모델, 데이터셋, 추론·지연 측정 설정 |
| `configs/infer/`, `configs/eval/` | 단독 추론, 평가, 비교 설정과 모델 목록 |
| `configs/prep/` | 전처리 단계별 실행 설정 |
| `configs/prep/sources/` | 소스별 분할 생성 설정 |
| `configs/prep/splits/` | 검토한 데이터셋 분할 계획 |
| `configs/data/` | 학습용 LibreYOLO 데이터셋 YAML |
| `configs/train/` | 학습, 모델, 실험, 추적 설정 |
| [`configs/export/export.yaml`](configs/export/export.yaml) | 모델 선택, 파일명, 저장 위치와 출력 검증 |

## 커밋 전 검사

커밋할 때 [Git 훅](.githooks/pre-commit)이 한 컨테이너에서 pytest와 Ruff를 실행한다.
문서(`docs/` 아래 파일과 `.md` 파일)만 스테이징하면 검사를 건너뛴다.
문서, 코드, 테스트를 나눠 커밋할 때는 먼저 모든 작업을 마친다.
문서를 먼저 커밋한다.
코드만 스테이징해도 작업 폴더의 테스트까지 검사한다.
바로 다음 커밋에 같은 테스트 변경을 모두 담으면 직전 통과 결과를 재사용한다.
검사한 파일을 수정하거나 일부만 스테이징하면 다시 검사한다.
