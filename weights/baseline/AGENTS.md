# 기준 가중치 관리

이 지침은 하위 폴더에도 적용한다.

## 1. 폴더 구성

```text
weights/baseline/
├── AGENTS.md
└── v<N>/
    ├── <모델>.pt       # git에서 빠진다. DVC 캐시에 저장한다
    └── <모델>.pt.dvc   # git에 올린다
```

- 가중치는 버전 폴더 `v<N>`에 넣는다. `N`은 1부터 1씩 올린다.
- 한 버전 폴더에는 같은 기준으로 만든 가중치만 넣는다.
  - 기준은 학습 시점과 조건이다. 예: 학습 전, 50 epoch 학습의 `last.pt`.
  - 한 폴더의 가중치는 `meta.role`이 같다.
  - 기준이 다르면 새 버전 폴더를 만든다. 기존 폴더에 섞지 않는다.
- 새 버전 폴더를 만들면 그 기준을 [DVC 추적](../../docs/wiki/specs/data/dvc-tracking.md)에 적는다.
- 버전 폴더에는 모델마다 `.pt` 1개와 포인터 1개를 둔다.
  - 파일 이름은 `<모델>.pt`다. `<모델>`은 `configs/train/model/`의 설정 이름이다.
  - 버전이 달라도 같은 모델은 같은 파일 이름을 쓴다.
- 버전 폴더 안에 하위 폴더를 만들지 않는다.
  - 예외: 새 P2 학습은 학습 코드가 `v1/<run_id>/`에 전이 가중치를 저장한다.
  - 이 폴더는 DVC로 추적하지 않는다. 추적하려면 먼저 사용자에게 묻는다.
- `v1`은 학습 시작 가중치 폴더다. 폴더 이름을 바꾸지 않는다.
  학습 설정과 `src/train/weights.py`가 이 경로를 쓴다.

## 2. 바꾸지 않는 것

- 등록한 `.pt`를 다른 파일로 바꾸지 않는다.
  - v1이 바뀌면 레지스트리의 `weights_sha256` 검사가 실패한다.
  - 교체가 꼭 필요하면 먼저 사용자에게 묻는다.
    승인을 받으면 3절의 절차로 포인터를 다시 만든다.
- 포인터의 `outs`를 손으로 고치지 않는다. `dvc add`가 쓴다.

## 3. 가중치 추가 절차

1. 대상 파일과 버전 폴더를 정한다. 버전 폴더는 1절을 따른다.
   - 학습 결과는 학습이 끝난 실행에서만 가져온다.
     학습 중에는 `last.pt`와 `best.pt`가 바뀐다.
   - 실행의 `run.json`에서 `execution.status`가 `completed`인지 확인한다.
2. `lab`에서 파일을 `cp`로 복사한다.
   - 옮기거나 하드링크를 걸지 않는다.
     학습을 재개하면 실행 폴더의 `last.pt`와 `best.pt`를 덮어쓴다.
3. 원본과 사본의 SHA-256을 비교한다. 두 값이 같아야 한다.
4. 프로젝트 루트에서 `lab`으로 `dvc add`를 실행한다.
5. 포인터에 `desc`와 `meta`를 적는다. 4절을 따른다.
   - `dvc add`를 다시 실행했으면 `desc`와 `meta`가 남았는지 확인한다.
6. 해당 포인터에 `dvc status`를 실행한다. 가중치와 일치해야 한다.
7. 문서와 설정을 갱신한다. 5절을 따른다.
8. 커밋한다.
   - 대상은 `.pt.dvc`와 문서다. `.pt`는 스테이징하지 않는다.
   - type과 scope는 `chore(weights)`다.
     예: `chore(weights): 50에폭 학습의 last.pt를 기준 가중치 v2로 등록`
   - 커밋 전에 메시지와 대상 파일을 사용자에게 보여 준다.

## 4. 포인터 작성 규칙

### 4.1 공통 필드

| 필드 | 내용 |
|---|---|
| `desc` | 한 문장 설명. 학습 시점과 클래스를 적는다 |
| `meta.model_id` | 모델 ID. 4.2절 형식을 따른다 |
| `meta.architecture` | `<모델>`. 파일 이름과 같다 |
| `meta.role` | `initial_baseline` 또는 `finetuned` |
| `meta.source` | 출처. 4.3절 형식을 따른다 |
| `meta.pretraining_epochs` | 사전 학습 epoch |
| `meta.finetuning_epochs` | 프로젝트 데이터로 학습한 epoch. 학습 전 가중치는 `0` |

- 역할의 뜻은 [모델 역할](../../docs/wiki/specs/evaluation/evaluation-protocol.md#2-모델-역할)을 따른다.
- 확인하지 못한 값은 `null`로 적는다. epoch도 같다.
  - 이유를 같은 줄에 주석으로 적는다.
  - 예: `start_epoch: null  # 체크포인트에 이 필드가 없다.`
- 해시는 SHA-256 64자를 모두 적는다.
- 경로는 프로젝트 루트 기준으로 적는다.
  예외: `source.checkpoint`는 `source.run_dir` 기준이다.

### 4.2 모델 ID

| 종류 | 형식 | 예 |
|---|---|---|
| 공식 배포 가중치 | `<모델>.pretrained` | `yolo9-s.pretrained` |
| 전이 직후 0에폭 가중치 | `<모델>` | 지금 추적하는 포인터는 없다 |
| 학습 결과의 특정 epoch | `<모델>.<실행 번호>.e<epoch>` | `yolo9_p2-s.run-003.e50` |

- 포인터의 ID와 모델 레지스트리(`configs/eval/models.yaml`)의 ID는 다를 수 있다.
  - 포인터의 `meta.model_id`를 읽는 코드는 없다. 평가 코드는 레지스트리의 ID만 쓴다.
  - 예: P2 학습 결과는 포인터에서 `yolo9_p2-s.run-003.e50`, 레지스트리에서 `yolo9_p2-s.run-003.best`이다.
- 레지스트리의 `<모델>.<실행 번호>.best`는 최고 체크포인트의 ID다.
  epoch를 고정한 사본에는 `.e<epoch>`를 쓴다.
  - 학습을 재개로 늘린 실행에서는 `.best`가 늘리기 전에 보존한 `weights/checkpoint/best_e<epoch>.pt`를 가리킬 수 있다.

### 4.3 출처 필드

| 종류 | `meta.source` | 함께 적는 필드 |
|---|---|---|
| 공식 배포 | `provider`, `filename`, `dataset`, `checkpoint_metadata.start_epoch` | 없음 |
| 전이 0에폭 | 옮겨 받은 가중치의 `model_id`, `path`, `sha256` | `initialization`: `run_id`, `libreyolo_version`, `dataset`, `seed`, `classes` |
| 학습 결과 | `run_dir`, `checkpoint`, `sha256`, `mlflow_run_id`, `epoch`, `best_epoch` | `initial_weights`: `model_id`, `path`, `sha256`<br>`training`: `dataset`, `libreyolo_version`, `classes` |

학습 결과의 값은 다음 위치에서 읽는다.

| 필드 | 읽는 위치 |
|---|---|
| `source.sha256` | 복사 전 원본 파일의 SHA-256 |
| `source.mlflow_run_id` | `run.json`의 `mlflow_run_id` |
| `source.epoch` | 체크포인트를 저장한 epoch. `results.csv`가 없으면 `train.log`를 본다 |
| `source.best_epoch` | 그 epoch까지 검증 `mAP50-95`가 가장 높은 epoch. 같은 곳에서 읽는다 |
| `initial_weights.sha256` | `run.json`의 `provenance.weights.sha256` |
| `initial_weights.path` | 위 해시와 같은 v1 파일 |
| `training.dataset` | `run.json`의 `provenance.dataset` |
| `training.libreyolo_version` | `run.json`의 `provenance.libreyolo_version` |

- `initial_weights`에는 학습이 실제로 읽은 가중치를 적는다.
  레지스트리의 비교 기준과 다를 수 있다.
  예: run-003은 `yolo9-s.pretrained`에서 시작했다. 같은 구조의 비교 기준은 없고, 학습한 YOLO9-S와 비교한다.
  이 차이는 포인터에 주석으로 적는다.
- `source.best_epoch` 뒤에는 `best.pt`가 그 시점이라는 주석을 단다.

## 5. 함께 갱신할 파일

| 대상 | 갱신하는 경우 |
|---|---|
| [DVC 추적](../../docs/wiki/specs/data/dvc-tracking.md) 1절 표 | 포인터를 추가하거나 지울 때 |
| `docs/wiki/log.md` | 위키 문서를 고칠 때 |
| `configs/eval/models.yaml` | 평가에 쓸 가중치의 경로나 해시가 바뀔 때 |
| `configs/train/model/*.yaml`, `src/train/weights.py` | v1 경로가 바뀔 때 |

- 위키 문서는 `docs/wiki/AGENTS.md`를 따른다.
  `version`을 올리고 `updated`를 고친다. `log.md` 맨 위에 항목을 넣는다.
- 문서에 파일 크기를 적지 않는다.
  크기는 포인터의 `outs.size`에서 관리한다. 문서에는 포인터를 연결한다.

## 6. 명령

모든 명령은 프로젝트 루트에서 실행한다.

```bash
# 학습 결과를 새 버전 폴더에 복사하고 해시를 비교한다.
docker compose run --rm lab mkdir -p weights/baseline/v3
docker compose run --rm lab cp <실행 폴더>/weights/last.pt weights/baseline/v3/<모델>.pt
docker compose run --rm lab sha256sum <실행 폴더>/weights/last.pt weights/baseline/v3/<모델>.pt

# 포인터를 만들고 일치를 확인한다.
docker compose run --rm lab dvc add weights/baseline/v3/<모델>.pt
docker compose run --rm lab dvc status weights/baseline/v3/<모델>.pt.dvc
```
