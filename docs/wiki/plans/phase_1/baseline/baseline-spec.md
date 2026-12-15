---
type: plan
version: "0.0.0-draft.11"
status: 진행
tags: [baseline, evaluation, acceptance, orin-nano, object-detection]
phase: [1, 2]
sources: ["wiki/records/experiments/baseline-comparison-e50.md", "wiki/records/libreyolo/libreyolo-metrics.md", "wiki/specs/training/training-architecture.md", "wiki/plans/phase_0/data/dataset-split-plan.md", "wiki/records/experiments/baseline-evaluation-report.md", "wiki/GLOSSARY.md"]
created: 2026-12-11
updated: 2026-12-15
---

# 기준선 정의

보행자 검출의 기준선을 정의한다.
기준선은 기준 모델과 학습·평가 조건을 묶은 비교 기준이다.
이 페이지는 Phase 1~2에 걸친 기준을 적는다.

- 학습 결과의 비교는 [baseline-comparison-e50](../../../records/experiments/baseline-comparison-e50.md)에 있다.
- [최종 평가 보고서](../../../records/experiments/baseline-evaluation-report.md)에는 후보별 검증·최종 평가 결과가 있다.

> [!warning] 초안
> 2절~5절의 값은 제안이다. 사용자가 아직 확인하지 않았다.
> 예외: 4.2절의 속도 목표(30 fps)와 그 근거는 사용자가 확인했다(2026-12-11).
> 확정할 항목은 7절에 모았다.

## 1. 용어

[모델 비교 용어](../../../GLOSSARY.md#모델-비교)와 [평가 역할](../../../specs/evaluation/evaluation-protocol.md#2-모델-역할)을 따른다.

- 기준 모델은 사용자가 지정한 `current_best`다.
- 기준 가중치(`initial_baseline`)는 파인튜닝 전후를 비교할 때 쓴다.
- `experiment=baseline`은 학습 설정이다. 실행에 `purpose=baseline` 태그를 붙인다.
- 기준선으로 쓸 실행은 3절의 학습 조건을 충족해야 한다.
- 합격 기준은 배포 후보가 충족해야 하는 정확도와 속도 조건이다.

## 2. 기준 모델

### 2.1 후보 (제안)

학습 중 검증 지표로 후보 2개를 제안한다.
값의 근거: [baseline-comparison-e50 1절](../../../records/experiments/baseline-comparison-e50.md#1-요약)

| 후보 | run | val mAP50-95 | 파라미터 | GFLOPs (640) | 장점 |
|---|---|---:|---:|---:|---|
| `yolo9_p2-s` | run-003 | 0.3450 | 7.84M | 47.83 | 정확도 1위. small 0.3211 |
| `dfine-s` | run-005 | 0.3241 | 10.22M | 25.31 | 연산량 최소. 정확도 2위 |

- 나머지 3개(`rfdetr-s`, `yolo9-s`, `yolox-s`)는 후보에서 뺀다.
  - `rfdetr-s`는 연산량이 77.82 GFLOPs로 가장 크다. 정확도는 3위다.
  - `yolo9-s`, `yolox-s`는 정확도가 4위, 5위다.
- 최종 선택은 Orin Nano 속도를 잰 뒤에 한다(4절).
- `yolo9_p2-s`의 연산량은 `dfine-s`의 약 1.9배다. 30 fps를 넘는지 먼저 잰다.
- 두 후보가 모두 속도 기준을 넘으면 test AP50-95가 높은 쪽을 고른다.

> [!note] 갱신됨 (2026-12-12)
> `yolox-s`는 [기본 학습 모델](../../../../../configs/train/train.yaml)이다.
> 50에폭 검증에서는 5위였다.
> [모델 레지스트리](../../../../../configs/eval/models.yaml)의 `current_best`는 아직 `null`이다.

## 3. 학습 조건 (제안)

| 항목 | 값 | 근거 |
|---|---|---|
| 데이터 | `detect-person-all-640` | 101·110 혼합, SSD 해상도 축소본 ([ADR-0008](../../../specs/adr/adr-0008-resized-ssd-training-copy.md)) |
| epoch | 50 | 5개 모델 모두 epoch 30~40에서 최고점이었다 |
| checkpoint | `best.pt` | val `mAP50-95`가 가장 높은 epoch ([libreyolo-metrics 6절](../../../records/libreyolo/libreyolo-metrics.md#6-학습률과-진행-상태)) |
| 검증·저장 간격 | 10 epoch | `train.yaml`의 `eval_interval`, `save_period` |
| seed | 0 | `train.yaml` |
| 하이퍼파라미터 | 모델별 LibreYOLO 기본값 | 튜닝하지 않았다 |
| 실행 | `experiment=baseline data=detect-person-all-640 train.epochs=50` | e50 run과 같다 |

- epoch 50을 쓰면 run-003, run-005를 다시 학습하지 않는다.
- epoch 100은 근거가 없다. 모델마다 11시간 넘게 걸린다(run-003 기준 50 epoch에 11.3 h).
- `experiment=baseline`의 기본값은 지금 `data: person`, `epochs: 100`이다.
  기준선 조건과 다르다. 설정을 맞출지는 7절에서 정한다.

> [!question] epoch 50 하락
> 5개 모두 epoch 50에서 val mAP50-95가 0.012~0.022 떨어졌다.
> `best.pt`를 쓰면 이 하락은 결과에 들어가지 않는다.
> 원인은 확인하지 않았다. [baseline-comparison-e50 5.2절](../../../records/experiments/baseline-comparison-e50.md#52-epoch-50에서-모두-떨어졌다)

## 4. 평가 조건

### 4.1 정확도 (test)

test 분할로 평가한다. test는 최종 평가에만 쓴다.
이 절의 지표 이름은 [평가 규칙](../../../specs/evaluation/evaluation-protocol.md#1-지표-이름)을 따른다.

| 항목 | 값 |
|---|---|
| 데이터 | `detect-person-all-640`의 test 분할 |
| 방법 | Phase 2 평가 코드(`scripts/eval/evaluate.py`). 조건은 [evaluation-protocol 5절](../../../specs/evaluation/evaluation-protocol.md#5-고정-평가-조건)을 따른다. `model.val`은 회귀 확인의 참고값이다 |
| 입력 크기 | 640 |
| 주 지표 | `AP50-95` |
| 보조 지표 | `AP50`, `AP_small`, `AP_medium`, `AR100`, `AR_small` |
| 출처별 평가 | 같은 `test` 예측을 `test-101.json`과 `test-110.json`으로 나눠 집계한다 |
| 제외 지표 | `AP_large`. 대형 정답 상자가 2개다 |

test 분할의 크기 분포는 다음과 같다.
기준: `annotations/test.json`의 `area`, `iscrowd` 0인 상자. 2026-12-11에 셌다.

| 크기 구간 (640×360 기준) | 상자 수 | 비율 |
|---|---:|---:|
| small (32² 미만) | 28,376 | 91.8% |
| medium (32² 이상 96² 미만) | 2,522 | 8.2% |
| large (96² 이상) | 2 | 0.0% |
| 합계 | 30,900 | |

| 파일 | 이미지 | 상자 |
|---|---:|---:|
| `test.json` | 15,055 | 30,900 |
| `test-101.json` | 12,927 | 22,278 |
| `test-110.json` | 2,128 | 8,622 |

- 소형 정답 상자가 전체의 91.8%다.
- 전체 `AP50-95`와 소형 구간의 `AP_small`을 구분한다.

### 4.2 속도 (Orin Nano)

목표는 Orin Nano에서 30 fps 이상이다.
30 fps는 프레임당 33.3 ms다.
Phase 2에서 지연 시간을 잰 장비는 RTX 5070 Ti다.
Orin Nano의 속도는 별도로 측정해야 한다.

목표는 배포 조건에서 정했다(2026-12-11 사용자 확인).

| 배포 조건 | 값 |
|---|---|
| Orin Nano 1대가 맡는 카메라 | 1대 |
| 배포 카메라의 fps | 30 fps |
| 필요한 처리 속도 | 30 fps (1대 × 30 fps) |

- 모든 프레임을 처리하려면 카메라 fps만큼 빨라야 한다.
- 학습 데이터 원본은 30 fps보다 느리다. 속도 목표는 학습 데이터로 정하지 않는다.
  - 101: 10 fps. 라벨 `meta`의 예시 1건 기준이다. 전체 분포는 세지 않았다([aihub-101-cctv 3.3절](../../../records/datasets/aihub-101-cctv.md#33-라벨-json-형식)).
  - 110: MP4 15 fps. 라벨 XML은 10 Hz다([aihub-110-child-zone 7절](../../../records/datasets/aihub-110-child-zone.md#7-mp4-프레임-대응)).

| 항목 | 제안 값 | 상태 |
|---|---|---|
| 기기 | Jetson Orin Nano (4GB / 8GB / Super 중 1개) | 미정 |
| 전원 모드 | 최대 성능 모드 | 미정 |
| 변환 | ONNX → TensorRT | 미정 |
| 정밀도 | FP16 | 미정. INT8은 정확도를 다시 잰다 |
| 입력 크기 | 640 | 미정 |
| batch | 1 | 미정 |
| 측정 범위 | 전처리 + 추론 + 후처리(NMS) | 미정 |
| warmup | 50회 | 미정 |
| 반복 | 500회 | 미정 |
| 통계값 | 평균 지연. p95도 함께 적는다 | 미정 |

- 측정 범위를 넓히면 fps가 낮아진다. 기준을 정할 때 범위를 함께 정한다.
- `dfine-s`는 NMS가 없다. 다른 모델과 같은 범위로 잰다.
- GFLOPs는 속도를 대신하지 않는다. 장비에서 직접 잰다([baseline-comparison-e50 4절](../../../records/experiments/baseline-comparison-e50.md#4-모델-크기와-연산량)).

## 5. 합격 기준 (제안)

배포 후보는 다음 두 조건을 모두 넘어야 한다.

1. test `AP50-95`가 기준선 이상이다.
2. Orin Nano에서 4.2절 조건으로 30 fps 이상이다.

- 1번은 상대 기준이다. 기준선보다 낮은 모델은 받지 않는다.
- 절대값 기준(예: test `AP50-95` 0.30 이상)은 아직 없다. 7절에서 정한다.
- 출처별(`test-101`, `test-110`) 기준을 따로 둘지는 7절에서 정한다.
- 기준선 자신도 2번을 넘어야 한다. 넘지 못하면 기준 모델을 다시 고른다.

## 6. 현재 상태 (2026-12-12)

| 항목 | 상태 |
|---|---|
| 기준선 후보 학습 | 완료. run-003, run-005 (50 epoch) |
| 평가 스크립트 | [`scripts/eval/evaluate.py`](../../../../../scripts/eval/evaluate.py) |
| 최종 평가 | 완료. [5개 모델의 파인튜닝 전후 비교](../../../records/experiments/baseline-evaluation-report.md#6-모델별-파인튜닝-전후-비교) |
| 기준 모델 | 미지정 |
| ONNX·TensorRT 변환 | 하지 않았다 |
| Orin Nano 측정 | 하지 않았다 |
| "Orin Nano 30 fps" 근거 | 배포 조건. Orin Nano 1대당 카메라 1대, 카메라 30 fps (2026-12-11 사용자 확인, 4.2절) |

## 7. 정해야 할 것

- [ ] 기준 모델: `yolo9_p2-s`, `dfine-s` 중 하나. 또는 Orin Nano 측정 뒤로 미룬다(2.1절 제안).
- [ ] epoch: 50(제안) 또는 100.
- [ ] checkpoint: `best.pt`(제안) 또는 `last.pt`.
- [ ] `experiment=baseline` 기본값을 기준선 조건에 맞출지. 지금은 `data: person`, `epochs: 100`이다(3절).
- [ ] 합격 기준의 절대값. 예: test `AP50-95`의 최솟값.
- [ ] 출처별 합격 기준. `test-101`, `test-110`에 따로 기준을 둘지.
- [ ] Orin Nano 세부 조건: 기기 종류, 전원 모드, 정밀도, 입력 크기, 측정 범위(4.2절).
- [x] 30 fps 기준의 출처: 배포 조건(Orin Nano 1대당 카메라 1대, 카메라 30 fps). 요구사항으로 확정했다(2026-12-11).

관련 페이지: [baseline-comparison-e50](../../../records/experiments/baseline-comparison-e50.md), [libreyolo-metrics](../../../records/libreyolo/libreyolo-metrics.md), [overview](../../../overview.md)
