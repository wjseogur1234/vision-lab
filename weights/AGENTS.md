# 외부 사전학습 가중치 관리

## 1. 폴더 구성

- 프로젝트 루트의 `weights/`에는 외부 사전학습 모델만 둔다.
- 공식 배포 파일명을 그대로 쓴다. 예를 들어 `LibreYOLO9s.pt`다.
- 포인터는 원본 옆의 `<배포 파일명>.dvc`에 둔다.
- [학습 설정](../configs/train/model/)과 [평가 레지스트리](../configs/eval/models.yaml)는 같은 파일을 읽는다.
- 직접 학습한 가중치는 해당 실행의 `outputs/runs/detect/<시각>/weights/`에 둔다.
  [학습 연장](../docs/wiki/specs/training/training-logging-design.md#학습-연장)과 [종료본 등록](../docs/wiki/specs/data/dvc-tracking.md#2-명령)을 따른다.
- P2 전이 직후 가중치는 개별 실행의 `weights/initial.pt`에 보존한다.
  이 파일을 DVC에 등록하려면 먼저 사용자에게 묻는다.

## 2. 바꾸지 않는 것

- 등록한 `.pt`를 다른 파일로 바꾸지 않는다.
  - 사전학습본이 바뀌면 레지스트리의 `weights_sha256` 검사가 실패한다.
  - 교체가 꼭 필요하면 먼저 사용자에게 묻는다.
    승인을 받으면 3절의 절차로 포인터를 다시 만든다.
- 포인터의 `outs`를 손으로 고치지 않는다. `dvc add`가 쓴다.

## 3. 가중치 추가 절차

1. 배포처와 파일명, 사전학습 데이터셋을 확인한다.
2. `lab`에서 배포 파일을 `weights/`에 둔다.
3. SHA-256을 계산한다. 배포처가 제공한 값이 있으면 대조한다.
4. 프로젝트 루트에서 `lab`으로 `dvc add`를 실행한다.
5. 포인터에 `desc`와 `meta`를 적는다. 4절을 따른다.
   - `dvc add`를 다시 실행했으면 `desc`와 `meta`가 남았는지 확인한다.
6. 해당 포인터에 `dvc status`를 실행한다. 가중치와 일치해야 한다.
7. 문서와 설정을 갱신한다. 5절을 따른다.
8. 커밋한다.
   - 대상은 `.pt.dvc`와 문서다. `.pt`는 스테이징하지 않는다.
   - type과 scope는 `chore(weights)`다.
     예: `chore(weights): LibreYOLO COCO 사전학습 가중치 등록`
   - 커밋 전에 메시지와 대상 파일을 사용자에게 보여 준다.

## 4. 포인터 작성 규칙

| 필드 | 내용 |
|---|---|
| `desc` | 배포처와 사전학습 데이터셋, 클래스 수 |
| `meta.model_id` | `<모델>.pretrained`. 예를 들어 `yolo9-s.pretrained` |
| `meta.architecture` | `configs/train/model/`의 모델 ID |
| `meta.role` | `initial_baseline` |
| `meta.source` | `provider`, `filename`, `dataset`, `sha256`, `checkpoint_metadata.start_epoch` |
| `meta.pretraining_epochs` | 사전학습 에폭. 모르면 `null` |
| `meta.finetuning_epochs` | `0` |

SHA-256은 64자를 모두 적는다. 프로젝트 경로는 저장소 루트 기준으로 적는다.
새 모델이 전이받은 외부 파일과 비교 기준을 구분한다.
예를 들어 P2가 읽은 외부 원본은 `LibreYOLO9s.pt`다.
성능은 학습한 YOLO9-S와 비교한다.

## 5. 함께 갱신할 파일

| 대상 | 갱신하는 경우 |
|---|---|
| [DVC 추적](../docs/wiki/specs/data/dvc-tracking.md) 1절 표 | 포인터를 추가하거나 지울 때 |
| `docs/wiki/log.md` | 위키 문서를 고칠 때 |
| `configs/eval/models.yaml` | 평가에 쓸 가중치의 경로나 해시가 바뀔 때 |
| `configs/train/model/*.yaml`, `src/train/weights.py` | 사전학습본 경로가 바뀔 때 |

- 위키 문서는 `docs/wiki/AGENTS.md`를 따른다.
  `version`을 올리고 `updated`를 고친다. `log.md` 맨 위에 항목을 넣는다.
- 문서에 파일 크기를 적지 않는다.
  크기는 포인터의 `outs.size`에서 관리한다. 문서에는 포인터를 연결한다.

## 6. 명령

모든 명령은 프로젝트 루트에서 실행한다.

```bash
# 새 외부 모델을 등록할 때 파일명과 해시를 먼저 확인한다.
docker compose run --rm lab sha256sum weights/LibreYOLOXs.pt
docker compose run --rm lab dvc add --no-relink weights/LibreYOLOXs.pt
docker compose run --rm lab dvc status weights/LibreYOLOXs.pt.dvc
```
