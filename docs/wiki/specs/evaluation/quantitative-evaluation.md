---
type: spec
version: "0.1.2"
tags: [quantitative-evaluation, metrics, slice-evaluation, person-detection]
phase: [2]
sources:
  - ../configs/eval/compare.yaml
  - wiki/records/experiments/detection-v2-results.md
  - wiki/GLOSSARY.md
  - wiki/plans/phase_2/evaluation/evaluation-spec.md
  - wiki/specs/tracking/mlflow-tracking-spec.md
  - wiki/specs/evaluation/evaluation-protocol.md
  - wiki/specs/data/metadata-schema.md
  - wiki/specs/evaluation/eval-inference-architecture.md
  - wiki/records/experiments/baseline-evaluation-report.md
  - wiki/plans/phase_2/evaluation/error-analysis-strategy.md
created: 2026-12-12
updated: 2026-12-29
---

# 정량적 평가 방법

두 모델 중 어느 쪽이 보행자를 덜 놓치는지 확인한다.
먼저 같은 검증셋에서 전체 미검출 수와 재현율을 비교한다.
이어서 날씨나 밀집도에 따라 결과를 나눠 본다.
둘 다 [정량 평가](../../GLOSSARY.md#평가-방법)에 속한다.

아래 [실측 예시](#yolo9-p2-s-검증-사례)는 기존 3분할에서 학습한 YOLO9-S와 P2를 비교한다.
군중 장면에서 놓친 사람이 많아 검토할 이미지를 좁힌 사례다.

```mermaid
flowchart LR
    G["정답과 예측"] --> M["전체 지표와 이미지별 결과"]
    M --> S["환경별 지표"]
    D["이미지 메타데이터"] --> S
    S --> Q["검토 질문과 이미지 선별 조건"]
    Q --> V["정성 평가"]
    V --> H["개선 가설과 후속 실험"]
    H -->|새 예측| G
```

## 1. 비교할 가중치와 분할을 정한다

[모델 레지스트리](../../../../configs/eval/models.yaml)에서 학습 가중치의 `initial_baseline`을 찾는다.
같은 구조의 사전 학습 가중치를 A, 학습 가중치를 B로 둔다.
P2는 `initial_baseline`이 비어 있다. 이때 A는 학습한 YOLO9-S다.
학습 가중치는 각 실행의 `weights/best-epoch-0050.pt`다.

| 대상 | A의 출처 | 비교할 때 확인할 점 |
|---|---|---|
| YOLOX-S, YOLO9-S, D-FINE-S, RF-DETR-S | COCO 80클래스 사전 학습 | 보행자만 평가한다. 개선 폭에는 1클래스 전환 효과도 포함된다. |
| YOLO9-P2-S | 학습한 YOLO9-S | 두 모델의 50에폭 구간 최고 체크포인트를 비교한다. |

모든 가중치에서 모델 클래스 0을 정답 범주 1로 연결한다.
개발, 조건 선택, 오류 분석에는 `val`을 쓴다.
현재 v2는 검증 결과로 보고한다. 별도 test는 없다.
[가중치와 클래스 대응](evaluation-protocol.md#3-평가-대상) · [분할 사용 규칙](evaluation-protocol.md#4-val과-test)

## 2. 평가 자료를 확인한다

| 자료 | 확인할 내용 |
|---|---|
| `outputs/fiftyone/audit/val/<데이터셋>/report.json`과 `issues.csv` | 파일 손상, 상자 범위, 클래스, 분할 간 중복을 확인한다. 표본 이미지에서 정답 상자를 확인한다. |
| `data/processed/full/<데이터셋>/annotations/<분할>.json` | 평가할 이미지 목록과 보행자 정답 상자 수를 확인한다. |
| `data/processed/full/metadata/<데이터셋>/` | `build.json`의 입력 해시를 확인한다. `images.csv`와 `objects.csv`는 모델 간에 재사용한다. |
| `outputs/workspace/detect/<timestamp>/` | `run.json`에서 실행 상태, 가중치 해시, 분할을 확인한다. `predictions.json`을 이미지 목록과 대조한다. |

`predictions.json`은 이미지마다 원소가 하나씩 있는 JSON 배열이다.
검출 결과가 없으면 `"detections": []`로 기록한다.
[평가 입력 검사](../../../../src/eval/inputs.py)는 행 누락이나 중복을 확인한다.
이미지 ID와 파일명, 모델 ID도 대조한다.
검사에서 실패하면 추론 범위와 저장 과정을 점검한다.
일부 이미지만 추론한 결과는 전체 평가에 사용할 수 없다.
전체 성능이 예상보다 낮으면 입력과 라벨부터 확인한다.
클래스 대응, 가중치 로딩, 상자 좌표 복원을 차례로 점검한다.
[검증 항목](../../plans/phase_2/evaluation/evaluation-spec.md#21-데이터-품질-검증-task-01) · [예측 파일 형식](eval-inference-architecture.md#52-추론-결과-predictionsjson)

기존 혼합 데이터의 분할 간 동일 파일은 27그룹이었다.
v2에서는 중복 영상과 연결된 촬영 묶음을 제외했다.
[데이터 검사와 한계](../../records/experiments/baseline-evaluation-report.md#2분할-v2-검증-결과)

## 3. 전체 성능을 측정한다

[평가 스크립트](../../../../scripts/eval/evaluate.py)는 가중치별로 예측과 지표를 저장한다.
검증 입력 크기는 640이다. 이미지당 예측은 최대 300개다.
중복 억제에 쓰는 IoU는 0.60이다.
D-FINE과 RF-DETR은 중복 억제를 쓰지 않는다.
[고정 평가 조건](evaluation-protocol.md#5-고정-평가-조건)

아래 표는 `metrics.json`을 읽는 순서다.

| 질문 | 항목 | 해석 방법 |
|---|---|---|
| 사람의 위치를 얼마나 정확히 찾는가? | `coco` | 신뢰도 0.001 이상인 예측을 쓴다. IoU 0.50부터 0.95까지 0.05 간격으로 AP를 구한다. 이 10개 값의 평균이 AP50-95다. AP50, AP75, 크기별 AP도 본다. |
| 몇 명을 놓쳤는가? | `fixed` | 신뢰도 0.25 이상인 예측을 점수가 높은 순서로 처리한다. IoU 0.50 이상인 정답과 1대1로 짝짓는다. 재현율과 미검출 수를 함께 본다. |
| 검출이 늘면서 오검출도 늘었는가? | `fixed`, `negatives` | 정밀도, F1, 오검출 수를 비교한다. 배경 이미지에서는 오검출이 발생한 이미지 수도 센다. |
| 운영 신뢰도는 얼마가 적절한가? | `best_conf`, `artifacts/curves/f1_conf.csv` | 검증 F1이 가장 높은 신뢰도를 고른다. 동점이면 낮은 값을 쓴다. 공통 기준 결과와 별도로 보고한다. |

공통 기준에서 짝을 찾은 예측은 TP다.
짝이 없는 예측은 FP, 짝이 없는 정답은 FN이다.
`per_image.csv`에서 이미지별로 `gt = tp + fn`과 `pred = tp + fp`를 확인한다.
정밀도는 `TP / (TP + FP)`, 재현율은 `TP / (TP + FN)`이다.
분모가 0이면 JSON은 `null`, CSV는 빈칸으로 표시한다.
[평가 지표](../../GLOSSARY.md#평가-지표) · [짝짓기와 기준값](evaluation-protocol.md#6-고정-기준값-지표)

## 4. 환경별 성능을 측정한다

1. `images.csv`에서 평가 분할을 고른다.
2. `file_name`으로 `per_image.csv`와 연결한다. `image_id`는 분할마다 겹칠 수 있다. v2의 ID에는 빈 번호도 있다.
3. 날씨, 시간대, 밀집도 등으로 이미지를 묶는다. 복합 조건의 예는 `weather+time_of_day`다.
4. 각 묶음의 이미지 수와 정답 수를 센다. TP·FP·FN을 합산한 뒤 정밀도와 재현율을 계산한다.
5. 해당 이미지의 예측과 정답으로 COCO AP를 다시 계산한다. 결과는 `slices.csv`에서 확인한다.

예를 들어 첫 이미지에서 1명 중 1명, 두 번째에서 9명 중 3명을 찾았다.
두 장의 재현율은 총 10명 중 4명을 찾았으므로 40%다.
이미지별 비율의 단순 평균 66.7%는 각 이미지에 같은 가중치를 준 값이다.

이미지가 50장 미만이거나 정답이 50개 미만이면 표본이 적다고 본다.
기본 설정에서 이런 행은 `low_sample=true`로 표시된다.
표본이 적은 조건은 일반화 성능을 판단할 때 제외한다.
배경 이미지는 정답이 0개이므로 오검출 수로 판단한다.
`missing`과 `unknown`은 각각 따로 집계한다.
해당 행의 `missing_share`는 그 행의 이미지 수를 전체 평가 이미지 수로 나눈 값이다.
예를 들어 1,000장 중 날씨가 `missing`인 이미지가 50장이면 `0.05`다.
복합 조건에서도 한 항목이라도 결측이면 비율을 적는다.
결측이 없는 행은 빈칸이다.
110은 날씨와 시간대가 모두 `missing`이다.
101의 `afternoon`, `dawn`을 주야간 판정으로 바꾸지 않는다.
[현재 메타데이터 항목](../data/metadata-schema.md#3-imagescsv)
크기별 재현율은 개별 정답 상자의 크기를 기준으로 구한다.
[메타데이터 키](../data/metadata-schema.md#2-저장-위치와-파일) · [슬라이스 계산](../../../../src/eval/slices.py) · [크기와 배경](evaluation-protocol.md#7-크기별배경-이미지-분석)

## 5. 변화량을 읽고 검토할 문제를 고른다

완료된 유효 실행 두 건의 `metrics.json`에서 `conditions`를 대조한다.
데이터셋·분할 해시, 입력 크기, 추론과 짝짓기 기준이 같아야 한다.
[비교 스크립트](../../../../scripts/eval/compare_models.py)에 A를 `run_a`, B를 `run_b`로 지정한다.
실행마다 `outputs/workspace/detect/<timestamp>/`가 새로 생긴다.
`metrics.json`은 전체 변화량, `comparison.csv`는 이미지별 변화를 담는다.
주 지표는 `coco.AP50-95.delta`다. 동일한 데이터의 예측 전체에서 계산한 두 AP를 뺀다.
같은 버전의 메타데이터로 양쪽 슬라이스를 계산한 경우 `slices_delta.csv`에서 조건별 변화량을 확인한다.
변화량은 B에서 A를 뺀 값이다. 미검출이 줄면 ΔFN은 음수다.
[비교 규칙](evaluation-protocol.md#10-비교-규칙) · [비교 폴더](eval-inference-architecture.md#56-비교-폴더)

### YOLO9-P2-S 검증 사례

`detect-person-all-640`의 평가 `run-007`(A)과 `run-002`(B)를 비교했다.
군중은 사람 정답 상자가 10개 이상인 장면이다.
아래 재현율과 오류 수에는 공통 기준을 적용했다.

| 범위 | 이미지 수 | 정답 수 | AP50-95 (A → B) | 재현율 (A → B) | FN (A → B) | FP (A → B) |
|---|---:|---:|---:|---:|---:|---:|
| 검증 전체 | 15,055 | 59,607 | 0.289537 → 0.344786 | 48.83% → 53.79% | 30,503 → 27,543 | 11,815 → 11,242 |
| 군중 | 1,078 | 22,236 | 0.222560 → 0.295573 | 37.78% → 43.49% | 13,836 → 12,566 | 2,400 → 2,090 |

군중 장면의 ΔFN은 12,566 − 13,836 = −1,270개다.
P2가 YOLO9-S보다 1,270개 덜 놓쳤다.
군중 재현율은 43.49% − 37.78% = 5.71%p 올랐다.
그래도 P2의 군중 재현율은 P2 전체보다 10.30%p 낮다.
전체 미검출의 45.6%가 군중 장면에서 발생했다.
이제 군중 장면에서 놓친 보행자의 크기와 겹침을 확인한다.
[두 모델의 실측값](../../records/experiments/baseline-evaluation-report.md#7-yolo9-s와-yolo9-p2-s-비교) · [군중 장면 집계](../../plans/phase_2/evaluation/error-analysis-strategy.md#12-정성정량-교차-관찰)

위 수치는 이전 3분할에서 측정했다.
새 비교에는 같은 v2 검증셋의 평가 실행 두 개가 필요하다.
[전체 가중치별 결과](../../records/experiments/detection-v2-results.md#6-전체-가중치별-정량-평가)에서 두 실행을 고른다.
컨테이너에서 읽을 수 있는 상대 경로를 `RUN_A`와 `RUN_B`에 넣는다.
[비교 명령](../../../../README.md#두-평가-실행-비교)의 기본값으로 검토 순위도 남긴다.

```bash
docker compose run --rm lab python scripts/eval/compare_models.py \
  run_a="$RUN_A" run_b="$RUN_B" dataset.split=val
```

110 전용 v2는 두 입력 모두 110 전용으로 평가한다.
비교할 때는 `dataset.ref=aihub110-person-100k-long640-filtered-s2-v1`을 지정한다.
[비교 설정](../../../../configs/eval/compare.yaml)의 `dataset.dir`은 이 값으로 결정된다.

## 6. 결과를 기록한다

보고서에 두 실행 ID와 조건, 표본 수, 변화량을 남긴다.
`density=crowd`와 `fn > 0`을 [정성 평가의 선별 조건](qualitative-evaluation.md#2-검토할-이미지를-고른다)으로 넘긴다.

기존 3분할 test를 재현할 때만 검증에서 고른 신뢰도 기준값을 `eval.override_best_conf`에 넣는다.
`metrics.json`에서 `best_conf.source`가 `val_fixed`인지 확인한다.
MLflow의 [평가 그룹](../tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)에서 두 Run의 지표를 확인한다.
비교 그룹의 `delta/` 지표는 B에서 A를 뺀 값이다.
기본 설정은 [예측과 짝짓기 결과](../tracking/mlflow-tracking-spec.md#77-artifacts)도 게시한다.
작업 폴더의 `predictions.json`과 `matches.jsonl` 링크로 같은 파일을 연다.
