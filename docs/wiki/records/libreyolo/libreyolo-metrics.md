---
type: record
version: "0.0.0-draft.11"
tags: [metrics, libreyolo, yolox, coco, mlflow, training]
phase: [1]
sources: ["wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/specs/training/training-architecture.md", "wiki/records/libreyolo/libreyolo-mlflow.md", "wiki/specs/adr/adr-0008-resized-ssd-training-copy.md", "wiki/specs/evaluation/evaluation-protocol.md", "wiki/GLOSSARY.md"]
created: 2026-12-07
updated: 2026-12-20
---

# LibreYOLO 학습 지표

학습 중 기록하는 지표의 뜻을 정리한다.
보행자 검출 모델 `yolox-s`의 학습 기록을 예로 든다.

> [!note] 근거
> `lab` 이미지의 LibreYOLO 1.8.0 소스를 2026-12-07에 확인했다.
> 확인한 파일은 `validation/coco_evaluator.py`, `validation/detection_validator.py`, `validation/base.py`, `training/loggers/base.py`, `training/trainer.py`, `models/yolox/trainer.py`다.
> 수치는 당시 `outputs/smoke/run-003/metrics.jsonl`에서 읽었다.
> `detect-person-all-mini`로 1에폭만 학습한 스모크 기록이다.

> [!note] 갱신됨 (2026-12-20)
> 아래는 LibreYOLO가 생성한 입력 지표다. vision-lab은 [진행 이력 변환](../../../../src/tracking/progress.py)을 거쳐
> `progress.json`에 기록한다. 같은 에폭의 원본과 일치하는 호환 별칭은 제거한다.
> [로컬과 MLflow 이름](../../specs/tracking/mlflow-tracking-spec.md#51-params와-metrics)을 참고한다.

## 1. 기록 위치와 이름

같은 지표가 로컬 파일과 MLflow에서 이름이 다르다.

| 구분 | 로컬 `metrics.jsonl` | MLflow |
|---|---|---|
| 손실 합계 | `train/loss` | `train/loss` |
| 손실 성분 | `train/iou_loss` 등 | `train/loss/iou` 등 |
| 학습률 | `lr/group0`~`lr/group2` | 같다 |
| 검증 지표 | `metrics/<이름>` | `val/<이름>` |
| 에폭 시간 | `time` | `time/epoch_seconds` |

- MLflow 이름은 LibreYOLO 로거가 만든다. `metrics/` 접두어를 `val/`로 바꾼다.
- 검증은 10 에폭마다 한다(`eval_interval=10`). 마지막 에폭도 검증한다.
- 검증하지 않은 에폭에는 검증 지표가 없다.
- test 분할은 학습 중에 계산하지 않는다.
- CPU·GPU 사용량은 시스템 지표다. [MLflow 기록 규격 5.1절](../../specs/tracking/mlflow-tracking-spec.md#51-params와-metrics)을 본다.

## 2. 학습 손실

train 분할에서 에폭 평균을 낸다. 낮을수록 좋다.
아래 네 성분은 YOLOX(`yolox-s`, `yolox-m`) 기준이다.
YOLOv9, D-FINE, RF-DETR은 손실 성분 이름과 구성이 다르다.

| 지표 | 뜻 |
|---|---|
| `train/loss` | 아래 네 성분의 합이다. 학습이 진행되는지 보는 기본 값이다 |
| `iou` | 예측 경계 상자와 정답 경계 상자의 겹침(IoU) 손실이다. 위치와 크기 오차를 나타낸다 |
| `obj` | 그 자리에 물체가 있는지 맞히는 손실이다. 오검출과 놓침에 반응한다 |
| `cls` | 클래스 손실이다. 클래스가 `person` 1개라 작다 |
| `l1` | 경계 상자 좌표의 L1 오차다. 증강을 끈 마지막 15 에폭에서만 쓴다. 그 전에는 0이다 |

- 예: run-003의 `train/loss` 7.108은 네 성분(2.532 + 3.253 + 0.657 + 0.666)의 합이다.
- `l1`이 0에서 값으로 바뀌면 손실 합계가 커진다. 학습이 나빠진 것이 아니다.

## 3. 검증 정확도 (COCO 지표)

val 분할로 계산한다. 값은 0~1이고 높을수록 좋다.

[평가 지표](../../GLOSSARY.md#평가-지표)와 [짝짓기](../../GLOSSARY.md#추론과-짝짓기)의 정의를 따른다.
`person` 단일 클래스에서는 같은 조건의 mAP와 AP가 같다.

| 지표 | 뜻 | 보는 것 |
|---|---|---|
| `mAP50-95` | IoU 기준 0.50~0.95(0.05 간격, 10단계) AP의 평균 | 주 지표. `best.pt` 선택 기준 |
| `mAP50` | IoU 0.50 기준 AP. 위치가 조금 틀려도 맞은 것으로 센다 | 보행자를 찾는지 |
| `mAP75` | IoU 0.75 기준 AP | 위치가 정확한지 |
| `mAP_small` | COCO 소형 구간의 AP | 작은 상자 |
| `mAP_medium` | COCO 중형 구간의 AP | 중간 크기 상자 |
| `mAP_large` | COCO 대형 구간의 AP | 큰 상자 |
| `AR1`, `AR10`, `AR100` | 이미지당 예측을 1·10·100개까지 볼 때의 평균 재현율. IoU 0.50~0.95 평균 | 놓친 보행자 |
| `AR_small`, `AR_medium`, `AR_large` | 크기별 평균 재현율(예측 100개까지) | 크기별 놓침 |
| `AR_max_det` | 이미지당 예측을 `max_det`개까지 볼 때의 평균 재현율 | 지금은 `AR100`과 같다 |
| `max_det` | 평가에 쓴 이미지당 최대 예측 수. 지금 100 | 설정값이다 |

- 이름 끝에 `(B)`가 붙은 지표는 Box 지표라는 뜻이다. 같은 값을 한 번 더 적은 것이다.
  예: `mAP50-95(B)` = `mAP50-95`.
- 크기는 COCO JSON의 상자 넓이로 구분한다. 촬영 거리는 알 수 없다.
- 프로젝트 메타데이터의 소형은 1,024 px² 미만이다.
  중형은 1,024 px² 이상 9,216 px² 미만이다.
  대형은 9,216 px² 이상이다. [크기 기준](../../specs/evaluation/evaluation-protocol.md#5-고정-평가-조건)
- 원본 해상도 데이터셋(`person`, `detect-person-all`)에서는 학습 입력 640으로 줄이기 전 넓이다.
  - 110은 3840×2160이다. 같은 크기로 보이는 사람도 101(1920×1080)보다 넓이가 4배 크다.
  - 그래서 110의 경계 상자는 더 큰 크기 구간에 들어간다.

> [!note] 해상도 축소본의 크기 구간 주의 ([ADR-0008](../../specs/adr/adr-0008-resized-ssd-training-copy.md))
> `detect-person-all-640`은 이미지와 COCO 경계 상자를 640×360으로 줄여 저장한다.
> 이 데이터셋으로 검증할 때는 32²·96² 픽셀 기준이 640×360 크기에 적용된다.
> 원본에서 `medium`·`large`였던 보행자가 축소본에서는 `small`로 이동한다.
> 따라서 원본 데이터셋과 축소본의 `mAP_small`·`mAP_medium`·`mAP_large`는 같은 기준으로 비교하지 않는다.
> 축소본 val의 상자 59,607개 중 small은 55,516개(93.1%), large는 5개다.
> 그래서 축소본에서 `mAP_large`는 비교에 쓰지 않는다. [baseline-comparison-e50 5.1절](../experiments/baseline-comparison-e50.md#51-val은-작은-보행자가-대부분이다)

> [!warning] `precision`과 `recall`은 이름과 뜻이 다르다
> `metrics/precision`은 `mAP50-95`와 같은 값이다.
> `metrics/recall`은 `AR100`과 같은 값이다.
> 위에서 정의한 정밀도와 재현율이 아니다.
> LibreYOLO 소스는 이 둘을 이전 버전 호환용 별칭으로 둔다(deprecated).
> 예: run-003에서 `precision` 0.118 = `mAP50-95` 0.118, `recall` 0.210 = `AR100` 0.210.

## 4. 신뢰도 기준값

| 지표 | 뜻 |
|---|---|
| `best_conf` | F1이 가장 높은 신뢰도 기준값이다. IoU 0.50으로 맞은 예측을 센다 |
| `best_conf_f1` | 그 기준값에서의 F1이다. F1 = 2 × 정밀도 × 재현율 ÷ (정밀도 + 재현율) |

- 이 두 값은 실제 정밀도와 재현율로 계산한다. 3절의 별칭과 다르다.
- 학습 로그의 `best_conf`는 LibreYOLO가 계산한 값이다.
- 별도 평가에서는 [검증 분할에서 기준값을 다시 구한다](../../specs/evaluation/evaluation-protocol.md#62-기준값).
  최종 평가에는 이 검증 기준값을 고정한다.
- 예: run-003의 `best_conf` 0.345, `best_conf_f1` 0.340.

## 5. 검증 속도

| 지표 | 뜻 |
|---|---|
| `speed/preprocess_ms` | 이미지 1장의 전처리 시간(ms) |
| `speed/inference_ms` | 이미지 1장의 모델 추론 시간(ms) |
| `speed/postprocess_ms` | 이미지 1장의 후처리(NMS 등) 시간(ms) |
| `speed/total_ms` | 검증 전체 시간 ÷ 이미지 수(ms) |
| `speed/total_s` | 검증 전체 시간(초) |
| `speed/images_seen` | 검증한 이미지 수 |

- `total_ms`는 앞의 세 값의 합보다 크다. 이미지 읽기와 평가 시간이 들어간다.
- 예: run-003은 추론 0.36 ms, 전체 27.8 ms다. 차이는 대부분 이미지 읽기다.
- 모델 속도는 `inference_ms`로 본다. 학습 장비의 읽기 속도는 `total_ms`에 드러난다.

## 6. 학습률과 진행 상태

| 지표 | 뜻 |
|---|---|
| `lr/group0`~`lr/group2` | 파라미터 그룹별 학습률. 세 값이 같다 |
| `epoch` | 에폭 번호. 1부터 센다 |
| `time` | 에폭 시간(초). 검증한 에폭은 검증 시간을 포함한다 |
| `validated` | 이 에폭에서 검증했는지 |
| `is_best` | 이 에폭이 지금까지 최고인지 |
| `current_metric`, `current_metric_name` | 이번 검증의 기준 지표와 값. 기준은 `mAP50-95`다 |
| `best_metric`, `best_metric_name`, `best_epoch` | 지금까지의 최고값과 그 에폭 |

- 학습률 일정은 YOLOX 기준 `yoloxwarmcos`다. 다른 모델 계열은 자체 일정을 쓴다.
  - 처음 5 에폭은 0에서 올린다(warmup).
  - 그다음은 cosine 곡선으로 내린다.
  - 마지막 15 에폭은 최소값(시작값의 5%)을 유지한다.
- `epoch`부터 `best_epoch`까지는 로컬 `metrics.jsonl`에만 있다.
- `best.pt`는 `mAP50-95`가 가장 높은 에폭의 가중치다.
- `patience=50`이다. 최고 에폭 뒤 50 에폭 동안 나아지지 않으면 멈춘다.

## 7. 보는 순서

1. `val/mAP50-95`로 모델을 비교한다.
2. `val/mAP50`과 `val/mAP75`로 찾기와 위치 정확도를 나눠 본다.
3. `val/mAP_small`로 소형 보행자 성능을 본다. 스모크 학습에서는 0.016~0.032였다.
4. `val/AR100`으로 놓친 보행자가 많은지 본다.
5. `train/loss`가 줄지 않으면 학습률과 데이터를 확인한다.
6. 출처별 성능은 같은 `test` 예측을 `test-101`과 `test-110`으로 나눠 본다.

관련 페이지: [mlflow-tracking-spec](../../specs/tracking/mlflow-tracking-spec.md), [libreyolo-mlflow](libreyolo-mlflow.md), [dataset-split-plan 6.4절](../../plans/phase_0/data/dataset-split-plan.md#64-detect-person-all-구성)
