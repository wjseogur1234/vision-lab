---
type: spec
version: "0.1.1"
tags: [evaluation, protocol, metrics, baseline, object-detection]
phase: [2]
sources: ["../src/eval/comparison.py", "../src/eval/pipeline.py", "../src/eval/detection_comparison.py", "wiki/specs/data/metadata-schema.md", "wiki/plans/phase_1/baseline/baseline-spec.md", "wiki/records/libreyolo/libreyolo-metrics.md", "wiki/records/experiments/baseline-comparison-e50.md", "wiki/plans/phase_2/roadmap/phase2-plan.md", "wiki/GLOSSARY.md", "wiki/records/experiments/detection-v2-results.md", "wiki/specs/data/dataset-identity.md"]
created: 2026-12-11
updated: 2026-12-29
---

# 평가 프로토콜

모델을 비교하기 전에 두 실행에서 같은 데이터와 판정 기준을 썼는지 확인한다.
혼합 v2와 110 전용 v2는 각각 따로 비교한다.

1. [모델과 가중치](#3-평가-대상), [데이터 분할](#4-val과-test)을 고른다.
2. [고정 조건](#5-고정-평가-조건)으로 평가하고 [짝짓기](#61-짝짓기) 결과를 확인한다.
3. [비교 규칙](#10-비교-규칙)에서 자동 검사와 직접 대조할 항목을 구분한다.
4. [정량 평가](quantitative-evaluation.md#6-결과를-기록한다)에 두 실행의 ID와 조건을 남긴다.

[요구사항](../../plans/phase_2/evaluation/evaluation-spec.md) · [합격 기준 제안](../../plans/phase_1/baseline/baseline-spec.md) · [코드 구조](eval-inference-architecture.md)

## 1. 지표 이름

[평가 지표](../../GLOSSARY.md#평가-지표)와 [짝짓기](../../GLOSSARY.md#추론과-짝짓기)의 정의를 따른다.
`person` 한 클래스만 평가한다. 같은 조건에서 AP와 mAP는 같다.
평가 결과에는 AP를 쓴다.

| 이름 | 뜻 | 계산 |
|---|---|---|
| `AP50-95` | IoU 0.50~0.95(0.05 간격) AP의 평균 | COCO 평가 |
| `AP50` | IoU 0.50 AP | COCO 평가 |
| `AP75` | IoU 0.75 AP | COCO 평가 |
| `AP_small`, `AP_medium`, `AP_large` | 크기 구간별 `AP50-95` | COCO 평가 |
| `AR1`, `AR10`, `AR100` | 이미지당 상위 예측을 각각 1·10·100개까지 쓸 때의 평균 재현율 | COCO 평가 |
| `AR_small`, `AR_medium` | 해당 크기의 정답에 대해 IoU 0.50~0.95에서 구한 평균 재현율 | COCO 평가 |
| `recall_small`, `recall_medium` | 고정 신뢰도와 짝짓기 IoU로 계산한 크기별 재현율 | 7절 |
| `precision`, `recall`, `F1` | 고정 기준값에서 센 TP·FP·FN으로 계산 | 6절 |
| `TP`, `FP`, `FN` | 고정 기준값의 짝짓기 결과 | 6절 |

- 학습 기록의 `val/mAP50-95`와 평가의 `AP50-95`는 같은 정의다.
- [LibreYOLO 학습 로그](../../records/libreyolo/libreyolo-metrics.md)의 `metrics/precision`은 `mAP50-95`다.
  `metrics/recall`은 `AR100`이다. 두 별칭은 고정 기준 지표에서 제외한다.
- AP 계산과 고정 기준값 계산은 따로 한다. 같은 예측 파일을 쓰지만 걸러 쓰는 기준이 다르다.

## 2. 모델 역할

| 역할 (`model.role`) | 뜻 | 바뀌는가 |
|---|---|---|
| `initial_baseline` | 프로젝트 데이터로 학습하기 전의 기준 가중치 | 바꾸지 않는다 |
| `finetuned` | 기존 학습의 첫 50에폭 중 검증 최고점 | 바꾸지 않는다 |
| `current_best` | 비교 후 사용자가 지정한 [기준 모델](../../plans/phase_1/baseline/baseline-spec.md) | 사용자가 새 기준 모델을 정하면 바꾼다 |
| `candidate` | 이후 개선 실험의 모델 | 실험마다 새로 생긴다 |

- 역할은 모델 레지스트리(`configs/eval/models.yaml`)에 적는다. 레지스트리가 기준이다.
- 평가 Run의 `model.role` tag는 평가 시점의 역할이다. 나중에 역할이 바뀌어도 tag는 그대로 둔다.
- 기준 모델은 한 번에 1개만 지정한다. 현재 `current_best: null`이다.
- `current_best`를 바꾸면 레지스트리를 고치고 커밋한다. 이력은 git에 남는다.

## 3. 평가 대상

같은 구조의 기준 가중치와 학습 가중치를 1쌍으로 묶는다.
파인튜닝 전후 비교는 COCO 사전 학습 4쌍만 보고한다.
[P2 성능 비교](../../records/experiments/baseline-evaluation-report.md#7-yolo9-s와-yolo9-p2-s-비교)는 학습한 `yolo9-s.063b4606.best`를 기준으로 한다.
기본 가중치 9개의 경로와 해시는 [모델 레지스트리](../../../../configs/eval/models.yaml)에서 확인한다.
[v2 평가 기록](../../records/experiments/detection-v2-results.md#실행별-합계-재확인)은 추가 가중치 7개의 결과도 포함한다.

| 모델 ID | 역할 | 가중치 | 비교할 기준 가중치 |
|---|---|---|---|
| `yolox-s.pretrained` | `initial_baseline` | `weights/LibreYOLOXs.pt` | — |
| `yolo9-s.pretrained` | `initial_baseline` | `weights/LibreYOLO9s.pt` | — |
| `dfine-s.pretrained` | `initial_baseline` | `weights/LibreDFINEs.pt` | — |
| `rfdetr-s.pretrained` | `initial_baseline` | `weights/LibreRFDETRs.pt` | — |
| `yolox-s.ac01bdb4.best` | `finetuned` | `outputs/workspace/detect/2026-12-08-15-11-23-000000/weights/best-epoch-0050.pt` | `yolox-s.pretrained` |
| `yolo9_p2-s.04c4875f.best` | `finetuned` | `outputs/workspace/detect/2026-12-08-21-29-38-000000/weights/best-epoch-0050.pt` | — |
| `yolo9-s.063b4606.best` | `finetuned` | `outputs/workspace/detect/2026-12-09-08-49-21-000000/weights/best-epoch-0050.pt` | `yolo9-s.pretrained` |
| `dfine-s.7670b377.best` | `finetuned` | `outputs/workspace/detect/2026-12-09-18-50-12-000000/weights/best-epoch-0050.pt` | `dfine-s.pretrained` |
| `rfdetr-s.a36bda31.best` | `finetuned` | `outputs/workspace/detect/2026-12-10-07-08-43-000000/weights/best-epoch-0050.pt` | `rfdetr-s.pretrained` |

- 기준 가중치 ID는 `<모델>.pretrained` 형식이다.
- 학습 가중치 ID는 `<모델>.<로컬 실행 UUID 앞 8자>.best`다. `run.json`의 `run_id`를 쓴다.
- 학습 가중치 5개는 연장 전 `best.pt` 사본이다(2026-12-13).
  100에폭 연장 뒤 3개 모델의 최고점이 바뀌었다.
  연장 전에 복사한 파일을 `weights/best-epoch-0050.pt`로 옮겼다. SHA-256은 같다.
  같은 실행의 `weights/last-epoch-0050.pt`는 50에폭 종료본이다.
  이 파일은 51에폭부터 학습을 이어 갈 때 썼다.
  [학습 연장](../training/training-logging-design.md#학습-연장)
- `<모델>`은 `configs/train/model/`의 이름과 같다.
- `yolo9_p2-s`는 YOLO9-S의 헤드에 P2 검출 분기를 추가한 모델이다.
  공통 층의 가중치를 유지하고 P2 연결층과 검출 분기를 초기화했다.
  P2 학습 `2026-12-08-21-29-38-000000`의 초기 상태는 저장되지 않았다.
  별도로 만든 [0에폭 초기화 실행](../../records/experiments/baseline-evaluation-report.md#부록-p2-초기화-확인)은 삭제했다.
  새 P2 학습의 초기 상태는 각 실행의 `provenance.baseline_weights`에서 확인한다.
  [P2 가중치 준비](../../records/libreyolo/libreyolo-models.md#yolo9_p2-s-가중치-옮겨-받기)
- 평가용 파일과 연장 후 최고점의 차이는 [체크포인트 구분](../../plans/phase_1/baseline/baseline-spec.md#3-학습-조건과-평가용-가중치)을 참조한다.

### 3.1 class 대응

| 모델 | 모델 class | 평가 category |
|---|---|---|
| 사전 학습 4종 | COCO 80개. `person`은 index 0 | index 0만 남긴다. `category_id` 1로 바꾼다 |
| 학습 가중치 5개 | 1개. `person`은 index 0 | `category_id` 1로 바꾼다 |

- 기존 가중치 9개의 `names`는 2026-12-11에 `lab`에서 읽었다.
- 평가 데이터의 `categories`는 `[{"id": 1, "name": "person"}]`이다.
- 사전 학습 모델은 추론할 때 `classes=[0]`으로 거른다. 나머지 class의 예측은 버린다.
- class 대응은 레지스트리의 `class_map`에 적는다. 예: `{0: 1}`.

## 4. val과 test

2026-12-20부터 [2분할](../../overview.md#42-분할)을 쓴다.
기존 val과 test를 합친 뒤 중복 영상과 연결된 촬영 묶음을 뺀다.
[제외 기준과 검사 결과](../../records/experiments/baseline-evaluation-report.md#2분할-v2-검증-결과)를 확인한다.
모든 모델에 같은 v2 검증 이미지와 정답을 쓴다.
학습 지표와 이전 3분할 결과는 따로 기록한다.
기존 두 AP를 평균하지 않는다.
남은 val 전체에서 지표를 다시 계산한다.
별도 test가 없으므로 검증 결과로 보고한다.

LibreYOLO 1.8.0의 COCO 학습 검증 로그에서
`metrics/precision`은 mAP50–95의 별칭이다.
`metrics/recall`은 AR100의 별칭이다.
고정 기준값의 P와 R은 6절을 따른다.
기존 최고 에폭은 이전 val 기준으로 유지한다.

### 이전 3분할 실행에만 적용하는 규칙

| 분할 | 쓰는 곳 | 횟수 |
|---|---|---|
| val | 파이프라인 개발, 기준값 분석, 슬라이스 평가, 정성 분석, 개선 전략 | 제한 없음 |
| test (`test.json`, `test-101.json`, `test-110.json`) | 확정한 조건으로 최종 비교 | 모델마다 1회 |

- test 평가 전에 5절 조건과 6절 기준값을 확정한다. 확정 뒤에는 바꾸지 않는다.
- test 결과를 보고 조건이나 기준값을 다시 고르지 않는다.
- test를 다시 돌려야 하면 이유를 MLflow Description에 쓴다. 이전 Run은 지우지 않는다.
- 출처별 test(`test-101`, `test-110`)는 `test.json`을 나눈 것이다. 같은 예측으로 함께 계산한다.

## 5. 고정 평가 조건

[추론 설정](../../../../configs/detection.yaml)과 [평가 설정](../../../../configs/eval/evaluate.yaml)을 함께 확인한다.
기본 비교는 혼합 v2에서 한다. 110 전용 평가는 110 v2로 고정한다.
한 비교 안에서는 모든 모델에 같은 조건을 적용한다.

| 항목 | 값 | 비고 |
|---|---|---|
| 데이터셋 | `multisource-person-long640-filtered-s2-v1` | 이전 이름은 `detect-person-all-640-2split-v2`다 |
| 분할 | v2 val 29,730장 | 4절 |
| 이미지 | 640×360 축소본 | [ADR-0008](../adr/adr-0008-resized-ssd-training-copy.md) |
| 입력 크기 (`imgsz`) | 640 | `rfdetr-s` 기본값 512를 쓰지 않는다 |
| 예측 신뢰도 하한 (`conf`) | 0.001 | AP 계산용. 고정 기준값 지표는 이 예측을 다시 거른다 |
| NMS IoU (`iou`) | 0.6 | LibreYOLO `val` 기본값과 같다. 학습 중 val과 맞춘다 |
| 이미지당 최대 예측 (`max_det`) | 300 | LibreYOLO 기본값 |
| COCO `maxDets` | 1, 10, 100 | COCO 기본값. 학습 중 val과 같다 |
| 크기 구간 | 소형 `area` < 32², 중형 32² ≤ `area` < 96², 대형 `area` ≥ 96² | 640×360 좌표 기준 |
| 배치 (정확도 추론) | 16 | 결과에 영향이 없어야 한다. 9절 |
| 장비 | RTX 5070 Ti 16 GB 1장 | 지연 시간은 이 장비 기준이다 |

- D-FINE과 RF-DETR은 NMS를 쓰지 않는다. `iou` 값의 영향이 없는지 구현에서 확인한다.
- LibreYOLO `predict`의 기본 `iou`는 0.45, `val`의 기본 `iou`는 0.6이다. 평가는 0.6으로 고정한다.
- 혼합 v2 val에 GT가 100개를 넘는 이미지가 2장 있다(최대 112개).
  COCO `maxDets` 100과 고정 기준의 예측 상한 300을 구분한다.
- 혼합 v2 val의 large 상자는 7개다. 도구가 `AP_large` 차이를 출력해도 모델 선정 근거에서는 제외한다.

## 6. 고정 기준값 지표

### 6.1 짝짓기

1. 예측 중 `score` ≥ `conf_fixed`인 것만 남긴다.
2. 이미지마다 예측을 `score` 내림차순으로 정렬한다.
3. 예측마다 아직 짝이 없는 GT 중 IoU가 가장 큰 것을 고른다.
4. 그 IoU가 `iou_match` 이상이면 TP다. 그 GT는 짝이 생긴다.
5. 아니면 FP다.
6. 짝이 없는 GT는 FN이다.

- `precision = TP / (TP + FP)`, `recall = TP / (TP + FN)`, `F1 = 2PR / (P + R)`.
- 분모가 0이면 값은 `null`이다. 0으로 쓰지 않는다.
- IoU는 COCO `bbox` `[x, y, w, h]`를 그대로 쓴다.

예를 들어 정답이 하나이고 `conf_fixed=0.25`, `iou_match=0.50`이라고 하자.
아래 세 예측의 IoU는 모두 같은 정답을 기준으로 잰 값이다.

| 신뢰도 | IoU | 판정 | 이유 |
|---:|---:|---|---|
| 0.90 | 0.50 | TP | IoU가 기준값과 같아 짝이 된다 |
| 0.80 | 0.85 | FP | 더 많이 겹치지만 이미 짝이 된 정답이다 |
| 0.20 | 0.70 | 제외 | 신뢰도 기준에 못 미쳐 짝짓기 전에 빠진다 |

결과는 TP 1개, FP 1개, FN 0개다.
[정밀도와 재현율](../../GLOSSARY.md#평가-지표)은 각각 0.5와 1이다.

### 6.2 기준값

| 항목 | 값 |
|---|---|
| 공통 고정 기준 | `iou_match` 0.50, `conf_fixed` 0.25 |
| 신뢰도 스윕 | `conf` 0.10~0.90, 0.05 간격 (17개). `iou_match` 0.50 |
| IoU 스윕 | `iou_match` 0.50~0.95, 0.05 간격 (10개). `conf_fixed` 0.25 |
| 모델별 `best_conf` | val 신뢰도 스윕에서 F1이 가장 큰 `conf`. 같으면 낮은 값 |

- 공통 기준(0.25)으로 모든 모델을 먼저 비교한다.
- `best_conf` 지표는 따로 적는다. 공통 기준 지표를 대신하지 않는다.
- 기존 3분할 test를 재현할 때만 `eval.override_best_conf`에 검증에서 정한 값을 넣는다.
  [평가 코드](../../../../src/eval/pipeline.py)는 `test`와 `test-*`에서 값이 없으면 중단한다.
  새 실행은 추론 전에 검사한다.
  예측을 재사용하면 원본 `run.json`의 분할을 읽고 새 폴더 생성 전에 검사한다.
  값은 0 이상 1 이하로 지정한다.
  해당 모델의 검증 결과와 일치하는지는 사용자가 확인한다.
- LibreYOLO 학습 기록의 `best_conf`와 이 `best_conf`는 계산 방법이 다르다. 섞어 쓰지 않는다.

### 6.3 confusion matrix

class가 1개라서 2×2 표로 적는다.

| GT \ 예측 | `person` | 배경 |
|---|---|---|
| `person` | TP | FN |
| 배경 | FP | — |

- 배경-배경(TN)은 검출에서 정의하지 않는다.

## 7. 크기별·배경 이미지 분석

- 크기별: COCO `AP_small`, `AP_medium`과 고정 기준값의 크기별 `recall`을 적는다.
  크기별 `recall`은 GT의 크기 구간으로 나눈다.
- [배경 이미지](../../GLOSSARY.md#검출-대상과-라벨)는 유효한 사람 정답 상자가 0개인 이미지다.
  [혼합 v2 val](../../records/experiments/baseline-evaluation-report.md#메타데이터와-배경-오검출)에는 배경 이미지가 2,744장 있다.
  110 전용 v2 val에는 배경 이미지가 없다.
  이때 배경 오검출률은 계산할 수 없다.
  오검출이 발생한 이미지 수와 오검출 수를 따로 적는다.
  라벨이 누락된 사람을 검출해도 오검출로 집계된다.

## 8. 보행자 안전 우선 지표

보행자를 놓치는 것(FN)이 잘못 찾는 것(FP)보다 위험하다.

- 모델을 비교할 때 `AP50-95`와 함께 `recall`과 `FN`을 반드시 적는다.
- `AP50-95`가 높아도 `recall`이 낮아지면 보고서에 따로 적는다.
- 슬라이스 평가도 `recall`과 `FN`을 먼저 본다.

## 9. 지연 시간

| 항목 | 값 |
|---|---|
| 장비 | RTX 5070 Ti (`lab` 컨테이너). Orin Nano가 아니다 |
| 배치 | 1 |
| warmup | 20장 |
| 측정 | val 앞 200장(파일 이름 순) |
| 범위 | 모델 호출 1회(전처리·추론·후처리 포함). 이미지 파일 읽기는 뺀다 |
| 통계 | 평균, p50, p95 (ms) |

[측정 코드](../../../../src/infer/pipeline.py)는 이미지 한 장의 모델 호출 전후에 CUDA를 동기화한다.
이렇게 해야 GPU 연산이 끝나기 전에 측정을 마치는 일을 피할 수 있다.
LibreYOLO 추론 결과의 `speed`는 비어 있어 프로젝트에서 직접 잰다.

예를 들어 `p95_ms=25`라면 측정한 호출의 약 95%가 25 ms 안에 끝났다.
나머지 호출은 더 오래 걸릴 수 있다.
`p50_ms`는 중앙값, `mean_ms`는 산술 평균이다.
세 값의 단위는 모두 ms/장이다.

- [지연 측정](../../../../src/workflows/detection.py)을 켜면 지정한 분할 파일이 필요하다.
  파일이 없으면 모델을 불러오기 전에 멈춘다.
- 정확도 추론(배치 16)의 지연 값은 참고만 한다. 비교에는 9절 값을 쓴다.
- Orin Nano 속도 기준(30 fps)은 Phase 2 범위 밖이다. [baseline-spec 4.2절](../../plans/phase_1/baseline/baseline-spec.md#42-속도-orin-nano)

## 10. 비교 규칙

[비교 명령](../../../../README.md#두-평가-실행-비교)의 `run_a`와 `run_b`에 서로 다른 평가 폴더를 지정한다.
변화량은 B에서 A를 뺀다. 같은 구조 4쌍은 파인튜닝 전후를 비교한다.
P2의 A는 학습한 YOLO9-S, B는 학습한 YOLO9-P2-S다.
[두 검증셋의 공통 표본](../../records/experiments/baseline-evaluation-report.md#두-검증셋의-110-표본-중복)을 고려해 혼합과 110 전용은 따로 비교한다.

등록된 데이터는 [UID와 입력 지문](../data/dataset-identity.md#72-평가-비교)을 대조한다.
이전 실행은 [입력 색인](../../../../data/registry/run-inputs.csv)에서 연결 근거를 확인한다.
이름만 같고 라벨이 달라진 경우 비교를 중단한다.

**도구가 자동으로 검사하는 항목**

| 항목 | 확인 범위 | 조건이 맞지 않을 때 |
|---|---|---|
| [실행과 가중치](../../../../src/eval/comparison.py#L153) | 서로 다른 UUID, `kind=eval`, `status=completed`, 무효 여부, 지표 파일 해시. 각 체크포인트를 해당 원본 경로·해시와 대조한다 | 비교 중단 |
| [데이터와 라벨](../../../../src/eval/comparison.py#L173) | 데이터 이름·버전, 분할과 해시, DVC 포인터의 내용 해시, 공유 이미지 포인터, COCO 라벨 해시, 클래스 대응 | 비교 중단 |
| [추론과 판정](../../../../src/eval/comparison.py#L15) | 입력 크기, 예측 수집 신뢰도, 추론 IoU, 검출 상한, 고정 신뢰도, 짝짓기 IoU | 비교 중단 |
| [평가 프로토콜](../../../../src/eval/pipeline.py#L273) | 평가기 이름, `metrics.py` 해시, `faster-coco-eval` 버전, 스윕 범위, `override_best_conf`를 포함한 `protocol` 전체 | 비교 중단 |
| [이미지별 판정](../../../../src/eval/detection_comparison.py#L25) | 예측·짝짓기와 이미지별 표를 대조한다. TP·FP·FN 합계, 정답 수와 고정 기준 예측 수를 검증한다 | 비교 중단 |
| [조건별 결과](../data/metadata-schema.md#비교할-메타데이터-고정) | 양쪽에 슬라이스가 있을 때 메타데이터와 결과 파일 해시를 확인한다 | 불일치하면 비교 실패. 한쪽이라도 없으면 조건별 비교 생략 |
| [지연 시간](../../../../src/eval/comparison.py#L59) | 측정 장비, 지연 측정 배치, 준비 횟수, 실제 장수, 분할, 표본 해시 | 지연 비교만 생략하고 `latency_skip_reason` 기록 |

**보고 전에 직접 확인할 항목**

1. 두 실행의 `run.json`에서 `inference.batch`와 `inference.device`를 확인한다.
   정확도 추론의 기준 배치는 16이다. 지연 측정의 배치 1과 구분한다.
   정확도 추론의 배치와 장비가 달라도 비교 도구는 이를 이유로 멈추지 않는다.
2. 5~6절의 지정값과 실제 조건을 대조한다.
   예를 들어 양쪽의 예측 수집 하한을 모두 0.25로 올려도 두 값은 같다.
   이 경우 AP 계산에 필요한 0.001 이상 0.25 미만 예측을 잃는다.
3. 원본 예측을 만든 실행의 Git 커밋, 수정 여부와 라이브러리 버전을 확인한다.
   `protocol.implementation_sha256`의 대상은 `src/eval/metrics.py` 한 파일이다.
   주석만 바꿔도 파일 해시가 달라져 두 실행의 비교가 중단된다.
   이때 입력 조건이 맞으면 [기존 예측을 같은 평가 코드로 다시 집계](eval-inference-architecture.md#기존-예측-재사용)한다.
   추론·전처리·좌표 변환 코드의 차이는 따로 확인한다.
4. DVC 포인터와 실제 이미지 파일의 일치 여부는 [DVC 검사](../data/dvc-tracking.md#2-명령)로 확인한다.
   포인터가 양쪽 모두 없으면 내용 해시 비교만으로 추적 여부를 보장할 수 없다.
5. MLflow에서 보고할 평가는 [유효 상태](../tracking/mlflow-tracking-spec.md#78-실패무효-run)를 확인한다.
   [이미지별 비교](qualitative-evaluation.md#4-같은-장면에서-파인튜닝-전후를-비교한다)는 양성 이미지의 F1과 배경 이미지의 FP를 구분한다.

### 10.1 회귀 확인

학습 당시와 같은 이미지·정답·가중치로 회귀를 확인한다.
v2 val은 평가 대상이 달라 아래 허용 차이를 적용하지 않는다.
v2는 다음 순서로 검증한다.

1. 평가한 분할의 이미지 수와 `predictions.json` 원소 수를 대조한다.
2. `per_image.csv`에서 각 행의 `gt = tp + fn`, `pred = tp + fp`를 확인한다.
3. 각 열을 합산한다. `metrics.json`의 `fixed`와 `artifacts/confusion_matrix.csv`를 대조한다.
4. [같은 예측을 다시 집계](eval-inference-architecture.md#기존-예측-재사용)한다.
   조건을 고정하고 `coco`와 `fixed`의 각 값이 일치하는지 확인한다.
5. 추론 재현성을 확인하려면 `run_dir=null`로 별도 평가를 실행한다.
   같은 가중치·장비·설정에서 AP 차이를 보고한다.
   [요구사항 NF-1](../../plans/phase_2/evaluation/evaluation-spec.md#3-비기능-요구사항)의 0.0005는 제안값이다.

합계가 맞아도 짝짓기나 AP 산식의 정확성까지 입증되지는 않는다.
[평가 코드 검토](../../records/experiments/evaluation-code-review.md#1-개선-우선순위)를 함께 확인한다.
[v2 판정 합계 대조](../../records/experiments/detection-v2-results.md#실행별-합계-재확인)와 [격리 재평가](../../records/datasets/dataset-migration-results.md#4-실행-기록과-복원-검증)는 별도 검증이다.

이전 학습 검증과 대조할 때만 다음 기준을 쓴다.

- 대상: 학습 가중치 5개의 val `AP50-95`
- 기대값: 각 학습의 첫 50에폭 내 최고점에서 기록한 val `mAP50-95` ([baseline-comparison-e50 1절](../../records/experiments/baseline-comparison-e50.md#1-요약))
- 허용 차이: 0.005 (제안 값). 넘으면 원인을 찾은 뒤 다음 단계로 간다.

> [!question] 허용 차이 0.005
> 학습 중 val과 평가는 추론 경로가 다를 수 있다. 예: 배치 구성, letterbox 처리.
> 0.005는 첫 실행 결과를 보고 다시 정한다.
