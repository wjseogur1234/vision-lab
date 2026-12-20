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
  [tracking.session](src/tracking/session.py)이 실행 상태와 `log.txt`를 관리한다.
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
| 추론용 모델 내보내기 | [workflows.export.run_export](src/workflows/export.py) |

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
기존 학습 기록과 가중치는 유지한다. v2에서 다시 평가해도 학습 기록의 최고 에폭은 바뀌지 않는다.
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
| [`configs/export/export.yaml`](configs/export/export.yaml) | 모델 선택, 파일명, 저장 위치와 출력 검증 |

## 검증과 평가 기록

데이터 검증, 추론, 평가, 모델 비교에서는 검수용 JPG를 생성하지 않는다.
`sample_count`, `seed`(데이터 검증), `visualize.*`(추론) 옵션은 없다.
이미지 디코딩, 중복 검사, 평가 지표와 성능 곡선은 유지한다.
평가 사례는 `qualitative/cases.csv`에, 모델 간 개선·저하 사례는 `comparison.csv`에 기록한다.
이전 파일 형식과의 호환을 위해 `image_path`는 빈 값으로, 검증 보고서의 `samples`는 빈 목록으로 둔다.
데이터 검증에서 `overwrite=true`를 쓰면 이번에 생성한 결과 파일만 교체한다.

### 기존 가중치 평가

[모델 목록](configs/eval/models.yaml)에서 `model_id`를 선택한다.
학습 모델에는 해당 실행의 `run.json`과 평가용 체크포인트가 필요하다.
아래 명령은 기존 YOLOX-S의 첫 50에폭 최고점을 혼합 v2에서 평가한다.
추론과 평가가 같은 `eval` 실행에 기록된다.

```bash
docker compose up -d mlflow
docker compose run --rm lab python scripts/eval/evaluate.py \
  model_id=yolox-s.ac01bdb4.best dataset=detect-person-all-640-2split-v2 split=val \
  tracking.description.objective=v2-validation \
  tracking.change_target=finetuning tracking.change_method=vanilla_finetune
```

설정만 확인할 때는 평가 명령 끝에 `--cfg job --resolve`를 붙인다.
MLflow를 쓰지 않을 때는 `tracking.kind=none`을 지정한다.
110 검수용 평가는 `dataset=detect-person-110-100k-640-2split-v2`로 바꾼다.
모델을 바꿀 때는 [평가 태그](docs/wiki/specs/tracking/mlflow-tracking-spec.md#73-확장-tags)도 목적에 맞춘다.
같은 검증셋을 쓸 때는 [메타데이터를 고정](docs/wiki/specs/data/metadata-schema.md#비교할-메타데이터-고정)한다.
[기존 예측 재집계](docs/wiki/specs/evaluation/eval-inference-architecture.md#기존-예측-재사용)와
[지표 검증](docs/wiki/specs/evaluation/evaluation-protocol.md#101-회귀-확인) 후 같은 조건의 두 평가를 비교한다.

### MLflow 실험 그룹

[기준선 실험](http://127.0.0.1:5000/#/experiments/9) `detect-person-all-640_baseline`에 학습 5건을 모았다.
Run Name은 실행 폴더와 같은 한국 시각이다.
MLflow의 Runs 표에서 `model.family`, `model.variant` 태그와 `batch`, `epochs` 파라미터를 함께 확인한다.

| 실행 | 연구 목적 설정 | 기본 실험명 예시 |
|---|---|---|
| 학습 | `tracking.experiment_objective=baseline_train` | `detect-person-all-640_baseline` |
| 제거 실험 | `tracking.experiment_objective=ablation` | `detect-person-all-640_ablation` |
| 독립 평가 | `tracking.experiment_objective=baseline_eval` | `detect-person-all-640-2split-v2_baseline-eval` |
| 두 평가 비교 | `kind=compare` | `detect-person-all-640-2split-v2_compare` |

그룹은 실제 학습 또는 평가에 사용한 데이터셋을 따른다.
모델이나 배치를 바꿔도 같은 연구 목적이면 같은 그룹으로 기록한다.
[이름 규칙과 예외](docs/wiki/specs/tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)를 참고한다.

### 실행 폴더와 로그

모든 실행을 `outputs/runs/<task>/YYYY-MM-DD-HH-MM-SS-ffffff/`에 둔다.
`Asia/Seoul`의 시작 시각을 사용하고, 같은 경로가 있으면 다음 마이크로초를 확보한다.
과거 기록에는 초까지만 있어 `000000`을 붙이고 `time_precision=seconds`로 표시했다.
기본 실험명은 `<데이터셋>_<연구 목적>`이다. `experiment_name`으로 직접 지정할 수 있다.
실험명은 `run.json`과 MLflow에서 확인한다. 로컬 UUID는 `run_id`, MLflow ID는 `mlflow.run_id`다.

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

[실행 목록](outputs/runs/detect/experiments.csv) · [실험 기록](outputs/runs/detect/EXPERIMENTS.md) · [평가 보고서](docs/wiki/records/experiments/baseline-evaluation-report.md)

예를 들어 YOLOX-S의 [실행 정보](outputs/runs/detect/2026-12-08-15-11-23-000000/run.json)에서
학습 데이터 버전과 재개 이력을 확인할 수 있다. CSV만 다시 만들려면 아래 명령을 실행한다.

```bash
docker compose run --rm lab python scripts/eval/index_runs.py
```

## 두 평가 실행 비교

[실행 목록](outputs/runs/detect/experiments.csv)에서 같은 분할로 평가를 완료한 `kind=eval` 두 건을 고른다.
두 경로를 `RUN_A`, `RUN_B`에 지정한다. 평가 명령의 기본 데이터는 혼합 v2다.

```bash
docker compose run --rm lab python scripts/eval/compare_models.py \
  run_a="$RUN_A" run_b="$RUN_B" \
  dataset.dir=data/processed/detect-person-all-640-2split-v2 dataset.split=val \
  comparison.max_improved=10 comparison.max_degraded=10
```

[비교 설정](configs/eval/compare.yaml)은 전체 AP50–95와 이미지별 F1을 구분한다.
변화량은 B에서 A를 뺀 값이다. 정답 상자가 없는 장면은 FP가 줄면 개선으로 분류한다.
기존 예측을 읽어 결과를 `outputs/runs/detect/<timestamp>/`에 `kind=compare`로 저장한다.
`metrics.json`에서 전체 지표를, `comparison.csv`에서 이미지별 판정과 새로 찾거나 놓친 정답 ID를 읽는다.
MLflow에는 변화량과 두 평가 실행의 ID가 남는다. 로컬만 쓰려면 `tracking.kind=none`을 지정한다.

110 검수에는 두 입력을 모두 110 v2로 평가하고 `dataset.dir=data/processed/detect-person-110-100k-640-2split-v2`를 지정한다.
FiftyOne을 다시 시작하면 두 실행의 판정을 가져온 뒤 순위가 있는 개선·저하 사례를 저장된 보기에서 확인할 수 있다.
두 평가 폴더와 원본 체크포인트가 필요하다. [검증 조건](docs/wiki/specs/evaluation/evaluation-protocol.md#10-비교-규칙)을 참고한다.

## AI Hub 110 검수 화면

`detect-person-110-100k-640`의 이미지와 `detect-person-110-100k-640-2split-v2`의 train·val 라벨을 연결한다.
검수 기록은 `outputs/data/train/detect-person-110-100k-640/train-review-v1/`의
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
2026-12-20에 이전 3분할 DB를 활성 목록에서 제거했다. 이관용 백업은 삭제했다.
기존 검수표는 train 라벨 해시가 일치할 때만 연결한다.
해당 버전의 로컬 평가가 없어도 정답과 학습 검수 후보를 열 수 있다.

`/eval`은 `outputs/runs/detect`에 읽기 전용으로 연결한다.
완료한 `kind=eval` 중 110 검증 분할의 이름, 라벨 해시, 이미지 수, conf 0.25, IoU 0.50이 맞는 실행을 읽는다.
`REVIEW_RUNS`로 실행 UUID 또는 폴더명을 쉼표로 구분해 선택할 수 있다.
`matches.jsonl`의 판정을 사용하며, `pred_<UUID 앞 8자>`에는 TP·FP, `eval_<UUID 앞 8자>_fn`에는 놓친 정답을 표시한다.
FiftyOne의 **Saved Views**에서 로컬 폴더와 MLflow Run Name의 타임스탬프를 검색한다.
평가 전체는 `<시각>`, 세부 판정은 `<시각>-tp`, `<시각>-fp`, `<시각>-fn`이다.
비교 결과는 비교 실행 시각을 따서 `<시각>-improved`, `<시각>-degraded`로 표시한다.
뷰 설명에서 모델 ID, 실험명, 실행 UUID와 연결된 MLflow Run ID를 확인한다.
기존 검수 뷰는 유지한다. [뷰 이름과 데이터 연결 규칙](docs/wiki/specs/evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)을 참고한다.
DB는 `fiftyone-state` 볼륨에 유지한다. 별도 내보내기가 필요할 때만 `outputs/fiftyone/`을 사용한다.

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
프로젝트 루트의 `weights/`에는 외부 사전학습 모델만 둔다.
[학습 초기화](configs/train/model/)와 [사전 학습 모델 평가](configs/eval/models.yaml)는 같은 외부 원본을 읽는다.
예를 들어 YOLO9-S와 P2 학습은 모두 `weights/LibreYOLO9s.pt`에서 시작한다.
파인튜닝 결과는 해당 학습의 `outputs/runs/detect/<timestamp>/weights/`에 둔다.
새 P2 학습은 가중치 전이 후 첫 epoch 직전에 기준 가중치를 저장한다.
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
| `weights/last.pt` | 마지막 epoch부터 학습 재개 |
| `weights/epoch-<NNNN>.pt` | 지정한 epoch의 중간 가중치 |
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

| 실행 목적 | 설정 | 로컬 결과 경로 | 기본 추적 |
|---|---|---|---|
| 학습·로그·체크포인트 동작 확인 | `experiment=smoke` | `outputs/runs/detect/<timestamp>/` | `none` |
| 기준선 모델 학습 | `experiment=baseline` | `outputs/runs/detect/<timestamp>/` | `mlflow` |

재개하면 처음 정한 실행 폴더와 MLflow Run ID를 유지한다.
연장 이력은 `run.json`의 `resumes`에 남긴다.
이관한 5개 모델의 50에폭 구간 최고 가중치는 `weights/best-epoch-0050.pt`다.
[모델 레지스트리](configs/eval/models.yaml)에서 경로와 해시를 확인한다.
학습 모델 ID는 `<모델>.<로컬 실행 UUID 앞 8자>.best` 형식이다. 예를 들어 P2는 `yolo9_p2-s.04c4875f.best`다.
학습 재개 시에는 `outputs/runs/detect/<timestamp>/`의 실제 경로를 쓴다.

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

## 이전 기록 복구

2026-12-20에 가중치를 DVC 캐시에서 복원해 검증한 뒤 이관용 백업 5개를 삭제했다.
이전 MLflow 실험과 이전 FiftyOne DB는 이 백업에서 복원할 수 없다.
기존 3분할 실험의 집계값은 [평가 보고서](docs/wiki/records/experiments/baseline-evaluation-report.md#기존-3분할-실험)에 남아 있다.

## DVC 데이터 관리

DVC는 가공 데이터, 학습용 YAML과 가중치 14개를 추적한다.
외부 원본 4개는 `weights/`에 있다. 각 학습 실행의 `weights/`에 최고점과 종료본을 한 쌍씩 둔다.

| 파일 | 용도 |
|---|---|
| `best-epoch-0050.pt` 5개 | [평가 레지스트리](configs/eval/models.yaml)가 지정한 첫 50에폭 중 최고점 |
| `last-epoch-0050.pt` 5개 | 50에폭 종료 당시 학습 상태 |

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
