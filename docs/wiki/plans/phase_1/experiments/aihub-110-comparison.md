---
type: plan
version: "0.1.0"
status: 대기
tags: [aihub-110, comparison, person-detection]
phase: [0, 1, 2]
sources: ["wiki/plans/phase_1/experiments/aihub-110-only.md", "wiki/plans/phase_1/experiments/aihub-110-mixed.md", "wiki/plans/phase_1/experiments/aihub-110-finetuning.md", "wiki/records/experiments/baseline-evaluation-report.md", "wiki/plans/phase_0/data/dataset-split-plan.md", "wiki/specs/evaluation/evaluation-protocol.md", "wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/records/experiments/detection-v2-results.md"]
created: 2026-12-15
updated: 2026-12-24
---

# AI Hub 110 비교 기준

어린이 보호구역 CCTV에서 보행자 미검출을 줄이는 실험이다.
검출 대상은 연령을 구분하지 않는 `person` 한 클래스다.
실험 번호는 이 비교에서만 쓴다.
각 행에서는 같은 모델로 진행한 두 실험을 비교한다.

| 확인할 효과 | 비교할 실행 | 맞춰야 할 조건 |
|---|---|---|
| 학습 출처를 101에서 110으로 바꾼 효과 | EXP-04 → EXP-01 | 모델 초기값과 총 갱신 횟수 |
| 110 일부를 101로 바꾼 효과 | EXP-01 → EXP-02 | 총 이미지 투입 횟수와 검증 목록 |
| 기존 혼합 모델에 110을 추가 학습한 뒤의 변화 | EXP-00 → EXP-03 | 1단계 가중치와 평가 조건. 추가 학습량은 따로 기록한다 |

프로젝트 기준 모델과 주 데이터는 아직 확정하지 않았다.

> [!note] 갱신됨 (2026-12-24)
> EXP-00은 학습과 [v2 평가](../../../records/experiments/detection-v2-results.md#6-전체-가중치별-정량-평가)를 마쳤다.
> EXP-01~04는 후속 연구 계획이다. 추가 학습은 시작하지 않았다.
> 12월 15일 계획의 기존 3분할과 중복 제거 절차를 [2분할 v2](../../../records/experiments/baseline-evaluation-report.md#2분할-v2-검증-결과)에 맞췄다.

## 1. 비교할 실험

| 실험 | 학습 데이터 | 시작 가중치 | 확인할 점 |
|---|---|---|---|
| EXP-00 | 기존 101·110 혼합 | 모델별 초기값 | 첫 50에폭 최고점을 고정한 v2 검증 성능 |
| EXP-01 [방법 A](aihub-110-only.md) | 110 | 모델별 초기값 | 110만 사용한 성능 |
| EXP-02 [방법 B](aihub-110-mixed.md) | 110과 101을 70대 30으로 혼합 | 모델별 초기값 | A에 101을 섞은 효과 |
| EXP-03 [방법 C](aihub-110-finetuning.md) | 기존 혼합 학습 후 110 | EXP-00의 첫 50에폭 최고점 | 110 추가 학습 전후 변화 |
| EXP-04 | 101 | 모델별 초기값 | 110을 쓰지 않은 대조군 |

EXP-00은 [학습 5건](../../../records/experiments/baseline-comparison-e50.md#실행과-가중치-찾기)을 재사용한다.
100에폭까지 연장했지만 비교 가중치는 첫 50에폭 구간에서 골랐다.
아래 두 모델은 후속 실험의 후보로 제안한 `dfine-s`와 `yolo9_p2-s`다.
[기존 평가 보고서](../../../records/experiments/baseline-evaluation-report.md)에서 두 모델의 강점이 달랐다.
아래 값은 당시 혼합 val의 110 구간 2,128장에 대한 기록이다.
AP는 신뢰도 하한 0.001, 정밀도·재현율·F1은 0.25에서 구했다.
v2에서 EXP-00을 대조할 때는 첫 50에폭의 `best`를 고른다.
`best100`은 전체 100에폭 중 최고점이다.

| EXP-00 모델 | AP50-95 | 정밀도 | 재현율 | F1 |
|---|---:|---:|---:|---:|
| dfine-s | 0.5306 | 0.5563 | 0.8515 | 0.6729 |
| yolo9_p2-s | 0.4982 | 0.8212 | 0.7870 | 0.8037 |

## 2. 데이터와 학습량

1. [혼합 v2](../../../../../data/processed/full/multisource-person-long640-filtered-s2-v1.dvc)의 train 70,169장을 출처별로 구분한다.
   101은 60,327장, 110은 9,842장이다.
   EXP-04는 이 중 101만 쓴다. 별도 `person` 데이터셋은 장소 배정이 다르다.
2. 기존 혼합 3분할의 110 이미지에서 파일 해시가 같은 쌍을 다시 확인했다.
   train–val 14쌍, train–test 13쌍이다. train 내부 중복 8그룹은 유지했다.
   v2는 학습 목록을 고정하고, 통합 val에서 관련 영상과 촬영 묶음을 제외했다.
   [제외 내역](../../../records/experiments/baseline-evaluation-report.md#제외-기준과-한계)을 따른다.
3. 각 방법의 학습 입력이 정해지면 실제 학습 목록과 두 val의 겹침을 다시 검사한다.
   특히 110 전용 70,000장을 쓰는 변형은 별도의 대조가 필요하다.
   현재 누출 검사는 기존 혼합 train 70,169장을 기준으로 했다.
4. A·B·EXP-04는 모델별 초기값과 시드를 맞춘다.
   640×360 이미지와 입력 크기 640을 쓴다.
   유효 배치 크기와 총 가중치 갱신 횟수를 맞춘다.
   검증 간격과 학습률 일정도 갱신 횟수에 맞춘다.
   학습 전 실제 설정으로 가능한지 확인한다.
5. C는 1단계와 2단계의 학습량을 따로 적는다.
   EXP-00과 C에는 기존 학습 비용이 들어간다.
   A와의 차이에는 학습량 효과도 포함된다.

## 3. 평가와 선택

[평가 규격](../../../specs/evaluation/evaluation-protocol.md#4-val과-test)에 따라 두 검증셋을 따로 평가한다.
v2는 train과 val로 구성한다. 독립 test가 없어 검증 결과로 보고한다.

| 검증 범위 | 장수 | 용도 |
|---|---:|---|
| 혼합 v2 전체 | 29,730 | 모델별 동일 조건 비교 |
| 혼합 v2의 110 | 3,876 | 미검출과 배경 158장의 오검출 확인 |
| 혼합 v2의 101 | 25,854 | 101 성능 하락 확인 |
| 110 전용 v2 | 27,389 | 110 재현율·미검출 추가 확인. 배경 이미지 없음 |

혼합 v2의 출처별 이미지 수는 3,876 + 25,854 = 29,730장이다.
110 전용 v2와는 [공통 이미지](../../../records/experiments/baseline-evaluation-report.md#두-검증셋의-110-표본-중복)가 있다.
두 검증셋의 표본 수와 결과를 합산하지 않는다.
[출처별 정답과 배경 분포](../../../records/experiments/baseline-evaluation-report.md#메타데이터와-배경-오검출)를 함께 확인한다.

- 110에서 재현율과 미검출 수를 먼저 본다.
  정밀도, 오검출 수, F1과 AP50–95를 함께 적는다.
  101에서도 같은 지표의 변화를 확인한다.
- AP의 신뢰도 하한은 0.001이다.
  고정 비교는 신뢰도 0.25와 IoU 0.50을 쓴다.
  임계값별 결과는 고정 비교와 분리한다.
- 실행 전에 허용할 오검출 수와 101 성능 하락 폭을 정한다.
  이 범위에서 110 미검출이 가장 적은 후보를 고른다.
  기준을 정하기 전에는 지표별 차이만 보고한다.
- [실행 기록](../../../specs/tracking/mlflow-tracking-spec.md)에 데이터 버전, 가중치 출처와 설정을 남긴다.
  결과표에는 학습·평가 실행 ID와 비교 대상도 적는다.
- MLflow에서 EXP-00 학습은 `detect-person-all-640_baseline`에 있다.
  각 데이터셋의 `baseline-eval` 그룹에서 개별 평가를 확인한다.
  비교는 같은 조건의 두 평가를 [비교 명령](../../../../../README.md#두-평가-실행-비교)에 전달한다.
  `run_a`는 기준, `run_b`는 비교 대상이다. 변화량은 `run_b − run_a`다.
