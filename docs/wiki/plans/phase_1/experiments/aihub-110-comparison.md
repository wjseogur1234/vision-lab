---
type: plan
version: "0.0.0-draft.2"
status: 대기
tags: [aihub-110, comparison, person-detection]
phase: [0, 1, 2]
sources: ["wiki/plans/phase_1/experiments/aihub-110-only.md","wiki/plans/phase_1/experiments/aihub-110-mixed.md","wiki/plans/phase_1/experiments/aihub-110-finetuning.md","wiki/records/experiments/baseline-evaluation-report.md","wiki/plans/phase_0/data/dataset-split-plan.md","wiki/specs/evaluation/evaluation-protocol.md","wiki/specs/tracking/mlflow-tracking-spec.md"]
created: 2026-12-15
updated: 2026-12-15
---

# AI Hub 110 비교 기준

어린이 보호구역 CCTV에서 보행자 미검출을 줄이는 실험이다.
검출 대상은 연령을 구분하지 않는 `person` 한 클래스다.
아래 실험 번호는 이 비교에서만 쓴다.
프로젝트 기준 모델과 주 데이터는 아직 확정하지 않았다.

## 1. 비교할 실험

| 실험 | 학습 데이터 | 시작 가중치 | 확인할 점 |
|---|---|---|---|
| EXP-00 | 기존 101·110 혼합 | 모델별 초기값 | 기존 50에폭 학습의 최고 성능 |
| EXP-01 [방법 A](aihub-110-only.md) | 110 | 모델별 초기값 | 110만 사용한 성능 |
| EXP-02 [방법 B](aihub-110-mixed.md) | 110과 101을 70대 30으로 혼합 | 모델별 초기값 | A에 101을 섞은 효과 |
| EXP-03 [방법 C](aihub-110-finetuning.md) | 기존 혼합 학습 후 110 | EXP-00의 최고 가중치 | 110 추가 학습 전후 변화 |
| EXP-04 | 101 | 모델별 초기값 | 110을 쓰지 않은 대조군 |

먼저 모델별로 비교한다. 후보는 `dfine-s`와 `yolo9_p2-s`다.
[기존 평가 보고서](../../../records/experiments/baseline-evaluation-report.md)에서 두 모델의 강점이 달랐다.
110 검증 분할에서 신뢰도 0.25로 측정한 결과다.

| EXP-00 모델 | AP50-95 | 정밀도 | 재현율 | F1 |
|---|---:|---:|---:|---:|
| dfine-s | 0.5306 | 0.5563 | 0.8515 | 0.6729 |
| yolo9_p2-s | 0.4982 | 0.8212 | 0.7870 | 0.8037 |

## 2. 데이터와 학습량

1. [혼합 분할](../../phase_0/data/dataset-split-plan.md)의 장소와 촬영 묶음을 유지한다.
   EXP-04도 혼합 분할의 101 학습 이미지만 쓴다.
   기존 `person`은 장소 배정이 다르다.
2. [품질 검사](../../../records/experiments/baseline-evaluation-report.md)에서 발견한 중복을 확인한다.
   110의 train–val 13쌍과 train–test 14쌍이다.
   새 학습 목록에서 해당 train 이미지를 뺀다.
   정리 전후 장수와 이미지 ID를 저장한다.
3. 기존 모델은 중복 이미지를 학습했을 수 있다.
   모든 모델에 같은 110 검증 목록을 쓴다.
   중복 13쌍의 검증 이미지를 제외한 결과도 함께 적는다.
4. A·B·EXP-04는 모델별 초기값과 시드를 맞춘다.
   640×360 이미지와 입력 크기 640을 쓴다.
   유효 배치 크기와 총 가중치 갱신 횟수를 맞춘다.
   검증 간격과 학습률 일정도 갱신 횟수에 맞춘다.
   학습 전 실제 설정으로 가능한지 확인한다.
5. C는 1단계와 2단계의 학습량을 따로 적는다.
   EXP-00과 C에는 기존 학습 비용이 들어간다.
   A와의 차이에는 학습량 효과도 포함된다.

## 3. 평가와 선택

- [평가 규격](../../../specs/evaluation/evaluation-protocol.md)에 따라 `val`로 비교한다.
  모델 선택과 임계값 조정에 `test`를 쓰지 않는다.
- 110에서 재현율과 미검출 수를 먼저 본다.
  정밀도, 오검출 수, F1과 AP50-95를 함께 적는다.
  101에서도 같은 지표의 변화를 확인한다.
- AP의 신뢰도 하한은 0.001이다.
  고정 비교는 신뢰도 0.25와 IoU 0.50을 쓴다.
  임계값별 결과는 고정 비교와 분리한다.
- 실행 전에 허용할 오검출 수와 101 성능 하락 폭을 정한다.
  이 범위에서 110 미검출이 가장 적은 후보를 고른다.
  기준을 정하기 전에는 지표별 차이만 보고한다.
- [실행 기록](../../../specs/tracking/mlflow-tracking-spec.md)에 데이터 버전, 가중치 출처와 설정을 남긴다.
  결과표에는 학습·평가 실행 ID와 비교 대상도 적는다.
