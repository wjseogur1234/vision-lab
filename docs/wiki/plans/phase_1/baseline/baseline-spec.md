---
type: plan
version: "0.1.0"
status: 진행
tags: [baseline, evaluation, acceptance, orin-nano, object-detection]
phase: [1, 2]
sources: ["wiki/records/experiments/baseline-comparison-e50.md", "wiki/records/libreyolo/libreyolo-metrics.md", "wiki/specs/training/training-architecture.md", "wiki/plans/phase_0/data/dataset-split-plan.md", "wiki/records/experiments/baseline-evaluation-report.md", "wiki/GLOSSARY.md", "wiki/records/experiments/detection-v2-results.md"]
created: 2026-12-11
updated: 2026-12-24
---

# 기준선 정의

보행자 검출 모델을 고를 때는 검출 성능과 기기 속도를 함께 본다.
기준 모델에 학습·평가 조건을 더한 것이 기준선이다.
기존 가중치의 검증 결과를 바탕으로 오류 사례를 검수한다.

| 판단할 일 | 근거 | 남은 일 |
|---|---|---|
| 비교 가중치 구분 | [첫 50에폭과 전체 100에폭](#3-학습-조건과-평가용-가중치) | 보고할 때 최고점을 고른 구간을 표시한다 |
| 기준 모델 선정 | [후보 2종](#21-후보-제안)의 기존 검증 결과 | v2 결과를 검토하고 `current_best`를 정한다 |
| 배포 가능 여부 | [속도 목표](#42-속도-orin-nano)와 [합격 기준 제안](#5-합격-기준-제안) | 측정 조건을 정한 뒤 대상 기기에서 잰다 |

> [!note] 갱신됨 (2026-12-24)
> [학습 기록](../../../records/experiments/baseline-comparison-e50.md)은 기존 3분할의 검증 점수다.
> [평가 보고서](../../../records/experiments/baseline-evaluation-report.md)는 v2 검사 결과와 과거 성능을 구분한다.
> [혼합 v2 결과](../../../records/experiments/detection-v2-results.md#혼합-v2)에서 YOLO9-P2-S의 F1은 66.84%였다.
> D-FINE-S의 재현율은 73.58%였다.
> 제안한 네 하한을 모두 통과한 모델은 없다.

> [!warning] 제안 범위
> 후보 2개와 합격 기준은 초안이다.
> Orin Nano 30 fps 목표는 2026-12-11에 확정했다.
> 구체적인 측정 조건은 4.2절에서 정한다.

## 1. 용어

[모델 비교 용어](../../../GLOSSARY.md#모델-비교)와 [평가 역할](../../../specs/evaluation/evaluation-protocol.md#2-모델-역할)을 따른다.

- 기준 모델은 사용자가 지정한 `current_best`다.
- 기준 가중치(`initial_baseline`)는 파인튜닝 전후를 비교할 때 쓴다.
- `experiment=baseline`은 학습 설정이다. 실행에 `purpose=baseline` 태그를 붙인다.
- 첫 비교는 3절의 체크포인트로 고정한다.
- 합격 기준은 배포 후보가 충족해야 하는 정확도와 속도 조건이다.

## 2. 기준 모델

### 2.1 후보 (제안)

기존 검증셋의 첫 50에폭 최고점으로 후보 2개를 제안했다.
[학습 요약](../../../records/experiments/baseline-comparison-e50.md#1-요약)과 [연산량](../../../records/experiments/baseline-comparison-e50.md#4-모델-크기와-연산량)을 기준으로 했다.

| 후보 | 모델 ID | 기존 val mAP50-95 | 파라미터 | GFLOPs (640) | 장점 |
|---|---|---:|---:|---:|---|
| `yolo9_p2-s` | `yolo9_p2-s.04c4875f.best` | 0.3450 | 7.84M | 47.83 | 정확도 1위. small 0.3211 |
| `dfine-s` | `dfine-s.7670b377.best` | 0.3241 | 10.22M | 25.31 | 연산량 최소. 정확도 2위 |

- 당시 다른 3개 모델의 순위는 [학습 기록](../../../records/experiments/baseline-comparison-e50.md#1-요약)에서 확인한다.
- v2 검증에는 학습 모델 5개를 모두 포함한다.
- P2의 연산량은 D-FINE의 약 1.9배다. 기기 속도는 따로 잰다.
- [모델 레지스트리](../../../../../configs/eval/models.yaml)의 `current_best`는 `null`이다.
  기본 학습 모델 `yolox-s`와 기본 평가 모델 `yolo9_p2-s`는 실행 기본값이다.

## 3. 학습 조건과 평가용 가중치

5개 모델은 `detect-person-all-640`에서 학습했다.
기존 train은 70,169장, 검증셋은 15,055장이다.
검증·저장 간격은 10에폭이다. 50에폭에서 100에폭까지 연장했다.
첫 50에폭 최고점은 모델에 따라 30 또는 40에폭이다.
[연장 전후 지표](../../../records/experiments/baseline-comparison-e50.md#1-요약)와
[학습 연장 절차](../../../specs/training/training-logging-design.md#학습-연장)를 참조한다.

| 학습 실행의 `weights/` | 쓰임 |
|---|---|
| `best-epoch-0050.pt` | 첫 50에폭 중 최고점. 기본 평가 목록의 학습 가중치 |
| `last-epoch-0050.pt` | 50에폭 종료 시점의 상태 |
| `best.pt` | 연장한 전체 100에폭 중 최고점 |
| `last.pt` | 마지막 학습 상태. 학습 재개에 사용 |

[v2 대표 가중치](../../../records/experiments/detection-v2-results.md#2-대표-가중치와-목표-격차)는 전체 100에폭에서 골랐다.
D-FINE-S와 RF-DETR-S는 두 구간의 최고점이 같다.
나머지 3종은 [100에폭 최고점](../../../specs/data/dvc-tracking.md#12-100에폭-최고점-복원)을 따로 확인한다.

[현재 학습 설정](../../../../../configs/train/train.yaml)의 기본 데이터는 `aihub101-person-s2-location-v1`이다.
[baseline 설정](../../../../../configs/train/experiment/baseline.yaml)도 같다.
기존 혼합 학습을 다시 실행할 필요는 없다.
[평가 대상](../../../specs/evaluation/evaluation-protocol.md#3-평가-대상)의 모델 ID로 가중치를 선택한다.

## 4. 평가 조건

### 4.1 정확도 (v2 val)

1. 혼합 v2 검증셋 29,730장으로 같은 조건에서 평가한다.
2. 정답 수, 예측 수, TP·FP·FN의 합계를 검증한다.
3. 사전 학습과 파인튜닝을 같은 구조 4쌍으로 비교한다.
4. P2는 학습한 YOLO9-S와 구조 차이를 비교한다.
5. 110 전용 v2 검증셋 27,389장은 별도로 보고한다.

주 지표는 `AP50-95`다. 재현율과 FN을 함께 기록한다.
소형 객체의 AP와 재현율도 확인한다.
[고정 평가 조건](../../../specs/evaluation/evaluation-protocol.md#5-고정-평가-조건)을 따른다.
기존 val과 test를 합친 뒤 중복 촬영 묶음을 제외했다.
별도 test가 없으므로 새 점수는 검증 결과다.

<details>
<summary>이전 3분할 test의 크기 분포 (2026-12-11)</summary>

기존 `annotations/test.json`에서 `iscrowd=0`인 상자의 `area`를 셌다.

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

</details>

### 4.2 속도 (Orin Nano)

목표는 Orin Nano에서 30 fps 이상이다.
프레임을 한 장씩 순서대로 처리한다면 한 장에 평균 1,000 ÷ 30 ≈ 33.3 ms를 쓸 수 있다.
예를 들어 한 장에 40 ms가 걸리면 초당 25장만 처리한다.
Phase 2의 지연 시간은 RTX 5070 Ti에서 쟀다.
배포 목표 달성 여부는 Orin Nano에서 따로 확인한다.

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

> [!note] 갱신됨 (2026-12-23)
> 아래 두 조건은 배포 후보를 비교하는 기존 초안이다.
> 납품 검수에는 [모델과 솔루션의 최소 성능 기준 제안](../../phase_2/evaluation/evaluation-spec.md#31-잔존보행자-vision-ai-최소-성능-기준-제안)을 참고한다.
> v2 검증셋의 AP50-95는 납품 검수에서 참고 지표다.

1. 같은 v2 검증셋의 `AP50-95`가 지정한 기준 모델 이상이다.
2. Orin Nano에서 4.2절 조건으로 30 fps 이상이다.

지금은 기준 모델도 기기 측정값도 없다.
이 초안으로 합격 여부를 정할 수 없다.

## 6. 현재 상태 (2026-12-24)

| 항목 | 상태 |
|---|---|
| 학습 | 5개 모델 모두 100에폭 완료 |
| 데이터 | [혼합·110 전용 v2 검사 완료](../../../records/experiments/baseline-evaluation-report.md#2분할-v2-검증-결과) |
| 정량 평가 | [두 검증셋의 지표 대조 완료](../../../records/experiments/detection-v2-results.md#실행별-합계-재확인) |
| 정성 평가 | 두 후보의 미검출·오검출 차이를 [같은 장면에서 검수](../../../specs/evaluation/qualitative-evaluation.md#4-같은-장면에서-파인튜닝-전후를-비교한다)한다 |
| 모델 내보내기 | [추론용 .pt 생성 및 검증](../../../specs/evaluation/eval-inference-architecture.md) 지원 |
| ONNX·TensorRT 변환과 Orin Nano 측정 | 미실시 |

## 7. 정해야 할 것

- [ ] 평가 검증 뒤 기준 모델을 정한다.
- [ ] 최소 성능 제안을 검토하고 출처별 합격 기준을 확정한다.
- [ ] Orin Nano의 기기 종류, 전원 모드, 정밀도와 측정 범위를 정한다.
- [x] 첫 비교에 쓸 체크포인트를 고정했다(3절).
- [x] 카메라 1대당 30 fps를 목표로 정했다(4.2절).

관련 페이지: [baseline-comparison-e50](../../../records/experiments/baseline-comparison-e50.md), [libreyolo-metrics](../../../records/libreyolo/libreyolo-metrics.md), [overview](../../../overview.md)
