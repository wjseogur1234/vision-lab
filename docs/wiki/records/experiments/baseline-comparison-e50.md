---
type: record
version: "0.0.0-draft.11"
tags: [training, baseline, comparison, libreyolo, object-detection]
phase: [1]
sources: ["wiki/records/libreyolo/libreyolo-models.md", "wiki/records/libreyolo/libreyolo-metrics.md", "wiki/specs/training/training-architecture.md", "wiki/specs/adr/adr-0008-resized-ssd-training-copy.md", "wiki/records/experiments/baseline-evaluation-report.md", "wiki/GLOSSARY.md"]
created: 2026-12-11
updated: 2026-12-18
---

# 기준선 50 epoch 모델 비교

`detect-person-all-640`으로 5개 모델을 50 epoch 학습했다.
이 페이지는 그 결과를 비교한다.
이 문서의 수치는 검증 분할(`val`)에서 얻었다.
최종 평가(`test`)는 [파인튜닝 전후 비교](baseline-evaluation-report.md#6-모델별-파인튜닝-전후-비교)와 [YOLO9-S 대비 P2 비교](baseline-evaluation-report.md#7-yolo9-s와-yolo9-p2-s-비교)에 있다.
각 실행의 [최고 체크포인트](../../GLOSSARY.md#모델-비교)와 프로젝트 기준 모델을 구분한다.

> [!note] 근거
> 각 run 폴더의 `run.json`, `status.json`, `train_config.yaml`, `metrics.jsonl`을 2026-12-11에 읽었다.
> MLflow `val/mAP50-95` 기록과 로컬 `metrics.jsonl` 값이 일치했다.
> 파라미터와 GFLOPs는 각 run의 `best.pt`로 셌다. 셈 방법은 4절에 적었다.

## 1. 요약

| 순위 | run | 모델 | val mAP50-95 | 최고 epoch | 파라미터 | GFLOPs (640) |
|---|---|---|---|---|---|---|
| 1 | run-003 | `yolo9_p2-s` | **0.3450** | 30 | 7.84M | 47.83 |
| 2 | run-005 | `dfine-s` | 0.3241 | 30 | 10.22M | **25.31** |
| 3 | run-007 | `rfdetr-s` | 0.2965 | 30 | 31.79M | 77.82 |
| 4 | run-004 | `yolo9-s` | 0.2899 | 40 | **7.20M** | 26.54 |
| 5 | run-002 | `yolox-s` | 0.2797 | 40 | 8.94M | 26.52 |

- 정확도는 `yolo9_p2-s`가 가장 높다. `yolo9-s`보다 0.055 높다.
- 연산량 대비 정확도는 `dfine-s`가 가장 좋다. 연산량이 가장 적고 정확도는 2위다.
- `rfdetr-s`는 연산량과 파라미터가 가장 크다. 정확도는 3위다.
- 5개 모두 epoch 30~40에서 최고점이고, epoch 50에서 떨어졌다(5.2절).

## 2. 비교 조건

### 2.1 같은 조건

| 항목 | 값 |
|---|---|
| 데이터 | `detect-person-all-640` (640×360 해상도 축소본, [ADR-0008](../../specs/adr/adr-0008-resized-ssd-training-copy.md)) |
| 분할 | train 70,169장, val 15,055장 |
| 클래스 | `person` 1개 |
| 시작 가중치 | 4개 모델은 COCO 사전 학습 가중치를 썼다. P2 헤드 변형 모델은 YOLO9-S의 호환 가중치로 초기화했다 ([libreyolo-models](../libreyolo/libreyolo-models.md#yolo9_p2-s-가중치-옮겨-받기)) |
| epoch | 50 (`train.epochs=50`) |
| 검증 | 10 epoch마다, 입력 640, COCO 평가(`maxDets` 100) |
| seed | 0 |
| 실행 | `experiment=baseline`, LibreYOLO 1.8.0 |
| 장비 | RTX 5070 Ti 16 GB 1장 |

- `experiment=baseline`의 기본 epoch는 100이다. 이 비교는 모두 50으로 덮어썼다.
- 하이퍼파라미터는 튜닝하지 않았다. 모델별 LibreYOLO 기본값을 썼다.

### 2.2 모델마다 다른 조건

| run | 모델 | optimizer | lr0 | 일정 | warmup | 증강을 줄이는 구간 | batch | 학습 크기 |
|---|---|---|---|---|---|---|---|---|
| run-002 | `yolox-s` | SGD | 0.01 | `yoloxwarmcos` | 5 | 마지막 15 epoch | 16 | 640 |
| run-003 | `yolo9_p2-s` | SGD | 0.01 | `linear` | 3 | 마지막 15 epoch | 16 | 640 |
| run-004 | `yolo9-s` | SGD | 0.01 | `linear` | 3 | 마지막 15 epoch | 16 | 640 |
| run-005 | `dfine-s` | AdamW | 0.0002 | `flat_cosine` | 2 | epoch 43부터 일부, 마지막 4 epoch 전부 | 16 | 640 |
| run-007 | `rfdetr-s` | AdamW | 0.0001 | `step` (`lr_drop` 100) | 0 | 없음 | 8 (`nbs` 16) | 800 |

- `rfdetr-s`의 batch 8은 GPU 메모리 때문이다. batch 16은 메모리가 부족했다.
  `nbs` 16으로 gradient를 2번 모아 실효 batch는 16이다.
- `rfdetr-s`의 학습 크기 800은 LibreYOLO 기본값이다.
  `multi_scale`이 가장 큰 크기(640 기준 +5단계)로 학습한다.
- `rfdetr-s`의 검증 간격 기본값은 1이다. 다른 run과 같게 `+train.eval_interval=10`으로 맞췄다.
- `rfdetr-s`의 학습률은 50 epoch 동안 1e-4로 일정했다.

## 3. 결과

### 3.1 최고 epoch 지표

| run | 모델 | mAP50 | mAP75 | small | medium | AR100 | AR_small | best_conf_f1 | best_conf |
|---|---|---|---|---|---|---|---|---|---|
| run-003 | `yolo9_p2-s` | **0.6246** | **0.3348** | **0.3211** | 0.6335 | **0.4952** | **0.4792** | **0.6214** | 0.251 |
| run-005 | `dfine-s` | 0.5983 | 0.3079 | 0.2938 | **0.6794** | 0.4636 | 0.4417 | 0.6011 | 0.502 |
| run-007 | `rfdetr-s` | 0.5593 | 0.2753 | 0.2631 | 0.6751 | 0.4222 | 0.3985 | 0.5815 | 0.399 |
| run-004 | `yolo9-s` | 0.5551 | 0.2650 | 0.2593 | 0.6484 | 0.4065 | 0.3840 | 0.5784 | 0.245 |
| run-002 | `yolox-s` | 0.5434 | 0.2548 | 0.2524 | 0.6038 | 0.3937 | 0.3742 | 0.5703 | 0.274 |

- `mAP_large`는 표에서 뺐다. val의 large 상자가 5개뿐이다(5.1절).
- 학습 기록의 `best_conf`는 모델별로 0.25~0.50이다. 별도 평가에는 [평가 기준값](../libreyolo/libreyolo-metrics.md#4-신뢰도-기준값)을 쓴다.
- 지표의 뜻: [libreyolo-metrics](../libreyolo/libreyolo-metrics.md)

### 3.2 학습 곡선 (val mAP50-95)

| run | 모델 | ep10 | ep20 | ep30 | ep40 | ep50 |
|---|---|---|---|---|---|---|
| run-002 | `yolox-s` | 0.2484 | 0.2571 | 0.2428 | **0.2797** | 0.2673 |
| run-003 | `yolo9_p2-s` | 0.2279 | 0.3336 | **0.3450** | 0.3433 | 0.3246 |
| run-004 | `yolo9-s` | 0.2174 | 0.2635 | 0.2714 | **0.2899** | 0.2707 |
| run-005 | `dfine-s` | 0.3131 | 0.3187 | **0.3241** | 0.3198 | 0.3019 |
| run-007 | `rfdetr-s` | 0.2866 | 0.2844 | **0.2965** | 0.2935 | 0.2781 |

- DETR 계열(`dfine-s`, `rfdetr-s`)은 epoch 10에 이미 높다. 그 뒤로는 0.010~0.011만 올랐다.
- YOLO 계열은 epoch 10에 낮다. 그 뒤로 0.03~0.12 올랐다.
- epoch 10 순위로 최종 순위를 판단하지 않는다. `yolo9_p2-s`는 epoch 10에 4위였다.

### 3.3 학습 시간

| run | 모델 | 시작 (UTC) | 학습 시간 | epoch 평균 |
|---|---|---|---|---|
| run-002 | `yolox-s` | 2026-12-08 06:11 | 6.3 h | 7.5분 |
| run-003 | `yolo9_p2-s` | 2026-12-08 12:29 | 11.3 h | 13.5분 |
| run-004 | `yolo9-s` | 2026-12-08 23:49 | 7.2 h | 8.6분 |
| run-005 | `dfine-s` | 2026-12-09 09:50 | 10.6 h | 12.7분 |
| run-007 | `rfdetr-s` | 2026-12-09 22:08 | 15.2 h | 18.2분 |

- epoch 시간은 `metrics.jsonl`의 `time` 합계다. 검증 시간을 포함한다.

## 4. 모델 크기와 연산량

| 모델 | 파라미터 | GFLOPs 512 | GFLOPs 640 | GFLOPs 800 |
|---|---|---|---|---|
| `yolox-s` | 8.94M | — | 26.52 | — |
| `yolo9-s` | 7.20M | — | 26.54 | — |
| `yolo9_p2-s` | 7.84M | — | 47.83 | — |
| `dfine-s` | 10.22M | — | 25.31 | — |
| `rfdetr-s` | 31.79M | 50.90 | 77.82 | 119.87 |

- 파라미터는 `best.pt`를 `LibreYOLO`로 읽어 `model.parameters()`로 셌다. 학습할 때만 쓰는 부분도 들어 있다.
- GFLOPs는 PyTorch `torch.utils.flop_counter.FlopCounterMode`로 셌다. 입력 1장, 후처리는 뺐다.
- `yolox-s`, `yolo9-s`, `dfine-s`의 값은 공개된 값과 거의 같다.
- `yolo9_p2-s`는 파라미터가 `yolo9-s`보다 9% 많다. 연산량은 80% 많다. P2 층이 stride 4 feature map에서 계산하기 때문이다.
- 512는 `rfdetr-s` 기본 추론 크기, 640은 검증 크기, 800은 이 run의 학습 크기다.

> [!warning] GFLOPs 한계
> `FlopCounterMode`는 `grid_sample`, softmax 같은 일부 연산을 세지 않는다.
> 그래서 `dfine-s`와 `rfdetr-s`는 실제보다 조금 적게 나왔을 수 있다.
> Orin Nano 속도는 장비에서 직접 잰다(Phase 2).

## 5. 관찰

### 5.1 val은 작은 보행자가 대부분이다

| 크기 구간 (640×360 기준) | val 상자 수 | 비율 |
|---|---|---|
| small (32² 미만) | 55,516 | 93.1% |
| medium (32²~96²) | 4,086 | 6.9% |
| large (96² 이상) | 5 | 0.0% |
| 합계 | 59,607 | |

- 기준: `data/processed/detect-person-all-640/annotations/val.json`의 `area`, `iscrowd` 0인 상자.
- `mAP50-95`는 사실상 small 성능이다.
- `mAP_large`는 상자 5개로 계산한 값이다. 비교에 쓰지 않는다.
- 크기 구간 기준: [libreyolo-metrics 3절](../libreyolo/libreyolo-metrics.md#3-검증-정확도-coco-지표)

### 5.2 epoch 50에서 모두 떨어졌다

| run | 모델 | 최고 → ep50 (mAP50-95) | 최고 → ep50 (small) |
|---|---|---|---|
| run-002 | `yolox-s` | 0.2797 → 0.2673 (−0.012) | 0.2524 → 0.2403 |
| run-003 | `yolo9_p2-s` | 0.3450 → 0.3246 (−0.020) | 0.3211 → 0.2966 |
| run-004 | `yolo9-s` | 0.2899 → 0.2707 (−0.019) | 0.2593 → 0.2385 |
| run-005 | `dfine-s` | 0.3241 → 0.3019 (−0.022) | 0.2938 → 0.2716 |
| run-007 | `rfdetr-s` | 0.2965 → 0.2781 (−0.018) | 0.2631 → 0.2436 |

- train loss는 5개 모두 epoch 50까지 내려갔다.
- `rfdetr-s`는 증강 설정과 학습률이 끝까지 바뀌지 않았다. 그래도 같은 크기로 떨어졌다.

> [!note] 갱신됨
> 처음에는 "마지막 구간에서 증강을 줄이는 것"을 원인으로 추정했다(run-002~005 기준).
> `rfdetr-s`는 증강을 줄이지 않았는데도 떨어졌다. 그래서 이 추정은 약해졌다.

> [!question] 가설: train 장소 과적합
> val은 train과 다른 장소다([dataset-split-plan](../../plans/phase_0/data/dataset-split-plan.md)).
> epoch 30~40 뒤에는 train 장소에 맞춰지고, 다른 장소의 작은 보행자를 놓친다고 본다.
> 아직 검증하지 않았다.
> 맞다면 `last.pt`에서 이어 학습해도 효과가 작다. 30~40 epoch에서 멈추는 편이 낫다.

### 5.3 소형 보행자 지표는 P2 모델에서 높았다

- 두 모델의 학습 일정은 같다. `yolo9_p2-s`는 `yolo9-s`에서 호환되는 가중치를 옮겼다.
- 최고 epoch 기준 small은 0.2593 → 0.3211(+0.062), AR_small은 0.3840 → 0.4792(+0.095)다.
- 연산량은 26.54 → 47.83 GFLOPs로 늘었다.
- 모델별 학습은 1회다. P2 층만의 효과는 분리할 수 없다.

### 5.4 `rfdetr-s`는 이 데이터에서 효율이 낮다

- 연산량은 `dfine-s`의 약 3배다(640 기준). 정확도는 `dfine-s`보다 0.028 낮다.
- 학습 크기 800, 학습률 고정 같은 기본 설정이 맞지 않았을 수 있다. 튜닝은 하지 않았다.

## 6. 한계

- val로 `best.pt`를 고르고 val로 비교했다. 최종 비교는 test로 한다.
- 검증을 10 epoch마다만 했다. 실제 최고점은 그 사이에 있을 수 있다.
- 모델마다 run이 1개다. seed에 따른 차이를 모른다. 0.01 정도의 차이는 의미가 있는지 판단하지 않는다.
- 하이퍼파라미터가 모델마다 다르다(2.2절). "튜닝하지 않은 기본 설정" 비교다.
- run-007(`rfdetr-s`)은 커밋 전 설정으로 시작했다(`git_dirty: true`, `09a6563`). 설정은 이후 `1a871ba`로 커밋했다. run 폴더의 `config.yaml`에도 남아 있다.

## 7. 다음 할 일

- [기준선 규격](../../plans/phase_1/baseline/baseline-spec.md)에 따라 기준 모델을 정한다.
- 5.2절의 가설을 확인하려면 검증 간격을 5에폭으로 줄여 비교한다.
- Orin Nano의 30 fps 충족 여부는 Phase 2 이후에 측정한다.

관련 페이지: [libreyolo-models](../libreyolo/libreyolo-models.md), [libreyolo-metrics](../libreyolo/libreyolo-metrics.md), [training-architecture](../../specs/training/training-architecture.md)
