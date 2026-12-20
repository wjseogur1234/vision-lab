# vision-lab

## 환경 구성

```bash
cp .env.example .env            # RAW_DATA_DIR에 원본 데이터 경로를 적는다
ln -s "<RAW_DATA_DIR>/<데이터셋 폴더>" data/raw/
docker compose build
git config --local core.hooksPath .githooks   # 커밋 전 pytest·Ruff 검사 훅
```

호스트에 NVIDIA 드라이버와 NVIDIA Container Toolkit이 필요하다.
`data/raw/` 아래 항목은 직접 마운트하지 않고 `.env`의 `RAW_DATA_DIR` 경로를 가리키는 심볼릭 링크로 둔다.

## 커밋 전 검사

커밋할 때 [Git 훅](.githooks/pre-commit)이 한 컨테이너에서 pytest와 Ruff를 실행한다.
문서(`docs/` 아래 파일과 `.md` 파일)만 스테이징하면 검사를 건너뛴다.
문서, 코드, 테스트를 나눠 커밋할 때는 먼저 모든 작업을 마친다.
문서를 먼저 커밋한다.
코드만 스테이징해도 작업 폴더의 테스트까지 검사한다.
바로 다음 커밋에 같은 테스트 변경을 모두 담으면 직전 통과 결과를 재사용한다.
검사한 파일을 수정하거나 일부만 스테이징하면 다시 검사한다.

## 코드 배치

- `configs/`에 실행 설정을 둔다.
- `scripts/`에서 명령 인자와 설정을 읽는다. 로그와 프로세스도 여기서 설정한다.
- `src/`에 처리 로직을 둔다. 함수는 일반 Python 값을 받는다.
- [`src/tracking/`](src/tracking/)에서 실행 폴더와 출처, MLflow 기록을 관리한다.
  [tracking.session](src/tracking/session.py)이 실행 상태와 `execution.log`를 관리한다.
  MLflow 기록에는 `tracking.train`과 `tracking.eval`을 쓴다.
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

[학습 재개](src/train/resume.py)는 저장된 설정과 체크포인트를 확인한다.
[가중치 관리](src/train/weights.py)는 이전 경로를 해석하고 기준 가중치를 보존한다.

전체 평가에는 분할의 모든 이미지가 필요하다.
일부 이미지만 추론하려면 단독 추론에서 `inference.limit`을 지정한다.
[평가 입력 검사](src/eval/inputs.py)는 이미지마다 예측 한 행을 요구한다.
탐지한 객체가 없어도 `"detections": []`를 기록한다.

## 데이터셋 만들기

초기 분할 목표는 train 70%, val 30%다. 평가용 v2는 val에서 중복 촬영 묶음을 제외한다. 데이터셋 이름에 `-2split`을 붙여 train과 val 두 분할을 표시한다. 클래스 이름은 `person`으로 유지한다.
기존 학습을 재현할 때는 해당 실행에 기록한 원래 데이터셋을 쓴다.

### 기존 3분할에서 전환

원본 데이터셋을 준비한 뒤 필요한 이름만 전달한다. 이미 만든 버전은 덮어쓰지 않는다.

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
기존 학습 기록과 가중치는 유지한다. 새 검증 결과에 따라 최고 에폭은 달라질 수 있다.
[평가 프로토콜](docs/wiki/specs/evaluation/evaluation-protocol.md#4-val과-test)을 따른다.

### 기존 학습을 유지한 평가용 v2

기본 평가는 `detect-person-all-640-2split-v2`를 쓴다.
110 검수용 평가는 `detect-person-110-100k-640-2split-v2`를 지정한다.
기존 3분할과 `-2split` 원본을 모두 준비한다. 이미 만든 v2는 덮어쓰지 않는다.

```bash
for base in detect-person-all-640-2split detect-person-110-100k-640-2split; do
  docker compose run --rm lab python scripts/data/filter_validation.py dataset="$base"
  docker compose run --rm lab python scripts/data/build_metadata.py dataset="$base-v2"
  docker compose run --rm lab python scripts/data/validate_dataset.py dataset="$base-v2"
done
```

[중복 영상 9쌍](configs/prep/exclusions/aihub110-duplicates-v1.yaml)과 분 단위 촬영 묶음을 따라 학습 영상에 연결된 검증 영상 10개를 제외한다.
`train.json`과 남은 val의 이미지·라벨 ID는 유지한다. 이미지는 원래 폴더를 공유한다.
`exclusions.csv`는 제외한 이미지와 원래 분할, `splits.yaml`은 적용된 배정과 제외 기준 해시를 담는다.
`validate_dataset.py`는 각 데이터셋의 분할 간 중복을 검사한다.
실제 혼합 학습셋과 두 val을 대조한 별도 검사 결과는 [평가 보고서](docs/wiki/records/experiments/baseline-evaluation-report.md#2분할-v2-검증-결과)에 있다.

### 원본에서 새로 만들기

```bash
docker compose run --rm lab python scripts/data/<파일명>.py [키=값 ...]
```

`<파일명>`은 아래 순서로 실행한다.

1. `build_raw_manifest`
2. `propose_splits`
3. `build_coco`

```bash
# 예
docker compose run --rm lab python scripts/data/build_raw_manifest.py dataset=[101]
docker compose run --rm lab python scripts/data/propose_splits.py
docker compose run --rm lab python scripts/data/build_coco.py name=person-2split splits@split_plan=aihub101-ped-v2-2split.splits
docker compose run --rm lab python scripts/data/build_coco.py name=person-mini-2split fraction=0.065
```

`propose_splits`는 `*-2split-proposal.splits.yaml`에 새 배정안을 쓴다. 기본 생성은 기존 train을 유지한 `*-2split.splits.yaml`을 읽는다.
새 배정안을 적용하려면 검토 후 `splits@split_plan=aihub101-ped-v2-2split-proposal.splits`를 지정한다.
원본에서 다시 표본을 뽑으면 기존 val과 test를 합친 결과와 달라질 수 있다.

설정은 `configs/prep/<파일명>.yaml`에 있다. `--cfg job`을 붙이면 최종 설정을 보여 준다.
첫 생성에는 요청한 이름을 쓴다. 같은 폴더나 학습용 YAML이 있으면 `-v2`, `-v3` 순으로 붙인다.
예를 들어 `person-mini-2split`가 있으면 다음 축소본은 `person-mini-2split-v2`다.
원본 출처는 `metadata.yaml`에 남는다. [이름 규칙](docs/wiki/specs/adr/adr-0005-processed-dataset-names.md)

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

## 검증과 평가 기록

데이터 검증, 추론, 평가, 모델 비교에서는 검수용 JPG를 생성하지 않는다.
`sample_count`, `seed`(데이터 검증), `visualize.*`(추론) 옵션은 없다.
이미지 디코딩, 중복 검사, 평가 지표와 성능 곡선은 유지한다.
평가 사례는 `evaluation/qualitative/cases.csv`에, 모델 간 개선·저하 사례는 `comparison.json`에 기록한다.
이전 파일 형식과의 호환을 위해 `image_path`는 빈 값으로, 검증 보고서의 `samples`는 빈 목록으로 둔다.
데이터 검증에서 `overwrite=true`를 쓰면 이번에 생성한 결과 파일만 교체한다.

### 실행 폴더와 로그

학습은 `train/`, 추론과 평가는 `valid/` 아래에 `<실험명>/<실행명>/`으로 저장한다.
모델·데이터·변형과 주요 조건이 같으면 같은 실험에 모인다.
[명명 규칙](docs/wiki/specs/tracking/mlflow-tracking-spec.md#4-run-이름-규칙) · [실험 색인](outputs/runs/detect/EXPERIMENTS.md)

```text
outputs/runs/detect/
├── train/
│   └── yolox-s_detect-person-all-640_baseline_bs16_100ep/
│       └── 2026-12-08_15-11_seed0/
│           ├── .hydra/          설정과 CLI 인자
│           ├── metadata/        run.json, environment.json, dataset.json
│           ├── logs/            execution.log, train.log
│           ├── metrics/         train.jsonl, val.jsonl
│           ├── checkpoints/     epoch-0010.pt, best.pt, last.pt
│           ├── artifacts/figures/
│           └── profiling/       이관한 자원 사용 이력
├── valid/
│   ├── <실험명>/<실행명>/        추론·평가 실행 시 생성
│   └── compare/                 모델 비교 시 생성
├── data/
│   ├── valid/<데이터셋>/         데이터 검사, 분포, 누출 검증
│   └── train/<데이터셋>/         학습 라벨 검수표
├── EXPERIMENTS.md
└── experiments.csv
```

학습 중 검증한 에폭별 지표는 해당 학습 실행의 `metrics/val.jsonl`에 유지한다.
`valid/`는 기존 가중치로 따로 실행한 추론과 평가를 담는다. 데이터 분할명은 `val`을 쓴다.

모델 식별자 `yolo9_p2-s`는 실험명에서 `yolo9-p2-s`로 표기한다.
`experiment=baseline`은 학습 설정을 선택한다. `naming.variant=aug-mixup`처럼 변형을 표시할 수 있다.
이름을 바꾸는 옵션은 실제 증강이나 모델 구조를 바꾸지 않는다.
`train.batch=32 train.epochs=50`이면 실험명 끝은 `bs32_50ep`다.
같은 실험을 같은 분에 같은 시드로 다시 시작하면 UUID 앞 8자가 붙는다.

평가의 예시는 `valid/yolo9-p2-s_detect-person-all-640-2split-v2_eval-finetuned-val_bs16/2026-12-20_17-27/`이다.
평가를 시작하면 같은 실행에 `logs/inference.log`와 `logs/eval.log`를 쓴다.
`evaluation/predictions.json`은 이미지별 예측의 JSON 배열이다.
`evaluation/metrics.json`은 전체 지표, `evaluation/matches.jsonl`은 이미지별 판정이다.
단독 추론 후 `run_dir`에 실행 폴더를 지정하면 그 폴더에 평가를 이어 쓴다.
MLflow에서 실험명과 실행명은 각각 상위 폴더명과 하위 폴더명이다.
새 실행 뒤 아래 명령으로 색인과 CSV를 갱신한다.

```bash
docker compose run --rm lab python scripts/eval/index_runs.py
```

## AI Hub 110 검수 화면

`detect-person-110-100k-640`의 이미지와 `detect-person-110-100k-640-2split-v2`의 train·val 라벨을 연결한다.
검수 기록은 `outputs/runs/detect/data/train/detect-person-110-100k-640/train-review-v1/`의
`groups.csv`, `reviewed.csv`, `delta.csv`를 사용한다.

```bash
docker compose up -d --build --no-deps fiftyone
docker compose logs -f fiftyone
```

서비스는 `scripts/review/fiftyone/app.py`를 실행한다. 이 폴더의 스크립트만 `lab`이 아니라 `fiftyone` 컨테이너에서 실행한다.

첫 등록이 끝나면 [FiftyOne](http://127.0.0.1:5151/datasets/detect-person-110-100k-640-2split-v2)을 연다.
저장된 보기에서 `train`, `val`로 분할을 선택한다.
`pending-4`는 검수 번호 477, 494, 535, 550의 미보정 사례를 모은다.
`added-v1`은 1차 보정 12장, `votes-4plus`는 4개 이상 모델이 동의한 후보를 보여준다.

- `ground_truth`는 원본 COCO 사람 박스다.
- `candidates`는 학습 이미지에서 기존 라벨과 겹치지 않은 모델 예측을 통합한 검수 후보이다.
- `added_v1`은 1차 검수에서 추가한 박스만 표시한다.

`docker compose stop fiftyone`으로 종료한다. 원본 파일은 읽기 전용이며 검수 태그와
가져온 라벨은 Docker 볼륨 `fiftyone-state`에 남는다. 재시작하면 저장된 데이터를 다시 연다.
입력 폴더가 없으면 서비스가 시작되지 않는다. Docker가 빈 폴더를 대신 만들지 않는다.

저장할 때 COCO 분할 파일, 검수 CSV 3개, 예상 건수의 해시를 함께 기록한다.
재시작할 때 해시나 건수가 다르면 App을 띄우지 않고 멈춘다. 검수 태그와 수정이 지워지므로 자동으로 다시 만들지 않는다.
새 입력으로 다시 만들려면 서비스를 멈추고 아래 명령을 한 번 실행한다.
다시 만든 뒤 App이 뜬다. `Ctrl+C`로 끝내고 평소처럼 서비스를 띄운다.

```bash
docker compose stop fiftyone
docker compose --profile review run --rm --service-ports fiftyone python /review/app.py --rebuild
```

### 데이터 버전과 모델 판정

기본 `REVIEW_DATASET`은 `detect-person-110-100k-640-2split-v2`다.
train 70,000장과 val 27,389장을 표시한다.
2026-12-20에 구 3분할 DB를 백업하고 활성 목록에서 제거했다.
기존 검수표는 train 라벨 해시가 일치할 때만 연결한다.
해당 버전의 로컬 평가가 없어도 정답과 학습 검수 후보를 열 수 있다.

`/eval`은 `outputs/runs/detect/valid`에 읽기 전용으로 연결한다.
앱은 `metadata/run.json`의 데이터셋, val 라벨 해시, 모델 역할과 완료 상태를 확인한다.
`evaluation/metrics.json`의 이미지 수와 조건을 대조한다. 고정 신뢰도 0.25, IoU 0.50을 쓴다.
같은 모델의 실행이 여러 개면 `REVIEW_RUNS`에 실행 UUID 또는 `<실험명>/<실행명>`을 쉼표로 구분해 지정한다.
`evaluation/matches.jsonl`의 예측 인덱스로 `evaluation/predictions.json`의 상자를 찾는다.
미검출은 정답 ID로 연결한다. 판정은 TP 초록, FP 빨강, FN 노랑으로 표시한다.
실행 ID와 두 파일의 해시가 같으면 저장된 판정을 재사용한다.

## 학습

MLflow에 기록할 때만 서버를 먼저 띄운다.

```bash
mkdir -p outputs/mlflow
docker compose up -d mlflow
```

학습을 실행한다.

```bash
docker compose run --rm lab python scripts/train/run_training.py [키=값 ...]
```

```bash
# 예: mini 데이터셋 1 epoch 확인 학습
docker compose run --rm lab python scripts/train/run_training.py experiment=smoke

# 예: person-2split 기준 모델 학습 (yolox-s, 100 epoch)
docker compose run --rm lab python scripts/train/run_training.py experiment=baseline

# 예: 후보 모델로 학습 (yolox-m, yolo9-t, yolo9-s, yolo9_p2-s, dfine-s)
docker compose run --rm lab python scripts/train/run_training.py experiment=baseline model=yolo9_p2-s

```

설정은 `configs/train/train.yaml`에 있다. `--cfg job`을 붙이면 최종 설정을 보여 준다.
공식 사전 학습 가중치는 `weights/baseline/v1/<모델 ID>.pt`에 둔다.
새 P2 학습은 가중치 전이 후 첫 epoch 직전에 기준 가중치를 저장한다.
경로는 `weights/baseline/v1/<run_id>/yolo9_p2-s.pt`다.
실행의 `metadata/run.json`에 기준 가중치 경로와 SHA-256을 기록한다.

P2 초기화만 확인할 때는 다음 명령을 쓴다.
0에폭 결과도 위의 실행별 경로에 저장한다.
공용 v1에는 COCO 사전 학습 가중치 4개만 둔다.
[기존 P2 초기화 기록](docs/wiki/records/experiments/baseline-evaluation-report.md#부록-p2-초기화-확인)

```bash
docker compose run --rm lab python scripts/train/run_training.py experiment=p2_baseline
```

| 실행 폴더 안의 파일 | 용도 |
|---|---|
| `checkpoints/best.pt` | 최고 검증 성능 평가 |
| `checkpoints/last.pt` | 마지막 epoch부터 학습 재개 |
| `checkpoints/epoch-<NNNN>.pt` | 지정한 epoch의 중간 가중치 |

`cache`는 `false`로 고정한다. 원본이 읽기 전용이라 디스크 캐시를 쓰지 않는다.
MLflow UI는 호스트의 `http://127.0.0.1:5000`에서 본다.
MLflow를 쓰는 새 학습은 기본으로 시스템 지표를 수집한다.
실행 화면의 **System metrics**에서 CPU·GPU 사용률과 메모리 사용량을 확인한다.
이 지표는 `lab`에서 보이는 장비의 사용량이다.
시스템 지표만 끄려면 `tracking.log_system_metrics=false`를 지정한다.

| 실행 목적 | 설정 | 로컬 결과 경로 | 기본 추적 |
|---|---|---|---|
| 학습·로그·체크포인트 동작 확인 | `experiment=smoke` | `outputs/runs/detect/train/<실험명>/<실행명>/` | `none` |
| 기준선 모델 학습 | `experiment=baseline` | `outputs/runs/detect/train/<실험명>/<실행명>/` | `mlflow` |

재개하면 처음 정한 실행 폴더와 MLflow Run ID를 유지한다.
연장 이력은 `metadata/run.json`의 `resumes`에 남긴다.
이관한 5개 모델의 50에폭 구간 최고 가중치는 `checkpoints/best-epoch-0050.pt`다.
[모델 레지스트리](configs/eval/models.yaml)에서 경로와 해시를 확인한다.
학습 모델 ID는 `<모델>.<로컬 실행 UUID 앞 8자>.best` 형식이다. 예를 들어 P2는 `yolo9_p2-s.04c4875f.best`다.
학습 재개 시에는 `train/<실험명>/<실행명>/`의 실제 경로를 쓴다.

## 이전 기록 복구

2026-12-20 이관 직전의 [복구본](outputs/backups/2026-12-20_14-02/)은 Git에서 제외한다.
`mlflow.db`와 `artifacts/`는 한 쌍이다. `fiftyone-state.tar`는 중지한 MongoDB 볼륨의 사본이다.
`migration.json`의 `relative`는 실험명과 실행명이다. 현재 경로는 `outputs/runs/detect/train/<relative>`다.
[경로 분리 직전의 백업](outputs/backups/2026-12-20_14-29/)에는 MLflow DB, 변경 전 설정과 실행 기록, 경로 대응표 `plan.json`이 있다.
이 사본은 경로 변경분만 복원하는 용도다. 처음 백업한 `train/`의 가중치는 사용 중인 가중치와 하드 링크로 연결되어 있다.
`backup-sha256.json`은 최초 복구본의 해시를 담는다.
[호환 링크 제거 전 백업](outputs/backups/2026-12-20_14-44/)의 `migration.json`에는 이전 경로와 모델 ID의 대응표가 있다.
`original/`에는 수정 전 파일이, `mlflow.db`에는 태그 수정 전 DB가 있다.
복구 확인은 별도 디렉터리와 빈 Docker 볼륨에서 한다. 운영 볼륨에 덮어쓰지 않는다.

## DVC 데이터 관리

DVC는 가공 데이터, 학습용 YAML, 기준 모델 가중치를 추적한다.
원본 이미지는 `RAW_DATA_DIR`에 연결한다.

포인터는 추적 대상 옆에 둔다.
추적 파일이 바뀌면 해당 경로에 `dvc add`를 다시 실행한다.

```bash
docker compose run --rm lab dvc status
docker compose run --rm lab dvc add weights/baseline/v1/yolox-s.pt
```

Git에는 `.dvc` 포인터와 DVC 설정을 기록한다.
팀 저장소를 DVC 원격으로 설정한 뒤 `dvc push`로 업로드한다.
다른 환경에서는 같은 Git 버전에서 `dvc pull`로 복원한다.
새 포인터를 등록하려면 [DVC 명령](docs/wiki/specs/data/dvc-tracking.md#2-명령)을 따른다.
