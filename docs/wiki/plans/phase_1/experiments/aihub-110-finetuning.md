---
type: plan
version: "0.1.1"
status: 대기
tags: [aihub-110, finetuning, person-detection]
phase: [0, 1, 2]
sources: ["wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/plans/phase_1/experiments/aihub-110-only.md", "wiki/records/experiments/baseline-evaluation-report.md", "wiki/specs/training/training-logging-design.md", "wiki/plans/phase_1/experiments/aihub-110-comparison.md", "wiki/specs/evaluation/evaluation-protocol.md", "wiki/records/experiments/baseline-comparison-e50.md", "../configs/eval/models.yaml", "wiki/records/experiments/detection-v2-results.md"]
created: 2026-12-15
updated: 2026-12-29
---

# AI Hub 110 단계별 파인튜닝

EXP-03은 혼합 학습 모델의 가중치만 가져와 새 학습을 시작한다.
이전 학습의 옵티마이저와 학습률 일정을 이어받지 않는다.
2단계는 [방법 A](aihub-110-only.md)와 같은 학습 목록을 쓴다.

> [!question] 가설
> 기존 혼합 학습 가중치에서 시작하면
> 101 성능 하락을 제한하면서 110 미검출을 줄일 수 있는가?

## 1. 1단계 가중치 선택

> [!note] 갱신됨 (2026-12-20)
> EXP-00의 두 후보는 100에폭 학습을 마쳤다.
> EXP-03의 110 추가 학습은 대기 중이다.

[v2 평가 결과](../../../records/experiments/detection-v2-results.md#6-전체-가중치별-정량-평가)에서 같은 모델의 `best`와 `best100`을 구분한다.
YOLO9-P2-S의 첫 50에폭 최고점은 30에폭이다.
전체 100에폭 최고점인 80에폭과 구분한다.

첫 비교는 [현재 평가 레지스트리](../../../../../configs/eval/models.yaml)의 EXP-00과 시작점을 맞춘다.
두 후보 모두 `weights/best-epoch-0050.pt`를 읽는다.
파일명의 `0050`은 최고점을 고른 구간의 끝이다.
두 모델이 실제로 최고점을 기록한 시점은 모두 30에폭이다.
표의 시각 링크는 각 체크포인트의 DVC 포인터를 연다.

| 모델 ID | 학습 실행 (KST) | 선택 에폭 | SHA-256 앞 12자 |
|---|---|---:|---|
| `yolo9_p2-s.04c4875f.best` | [2026-12-08-21-29-38-000000](../../../../../outputs/workspace/detect/2026-12-08-21-29-38-000000/weights/best-epoch-0050.pt.dvc) | 30 | `c82c2c6db0ca` |
| `dfine-s.7670b377.best` | [2026-12-09-18-50-12-000000](../../../../../outputs/workspace/detect/2026-12-09-18-50-12-000000/weights/best-epoch-0050.pt.dvc) | 30 | `4c88bd05b16d` |

[연장 결과](../../../records/experiments/baseline-comparison-e50.md#1-요약)에서 P2의 전체 최고점은 80에폭이다.
P2의 `weights/best.pt`를 쓰면 출발점도 달라진다. 별도 변형으로 구분한다.
D-FINE-S의 두 최고점 파일은 해시가 같다. 같은 조건으로 중복 실행할 필요가 없다.

## 2. 2단계 시작 절차

1. 원본 실행 ID와 가중치의 SHA-256을 기록한다.
2. [학습 실행 코드](../../../../../src/train/runner.py)의 가중치 로딩 경로를 확인한다.
   P2 기본 설정은 빈 모델에 가중치를 옮긴다.
   학습된 P2 검출층까지 복원되는지 확인한다.
3. 가중치를 갱신하기 전에 같은 검증 이미지로 추론한다.
   같은 추론 설정에서 1단계 모델과 예측을 대조한다.
   결과가 다르면 추가 학습 전에 파일 해시와 P2 검출층 복원을 확인한다.
   이 차이를 남겨 두면 초기화와 추가 학습의 영향을 구분하기 어렵다.
4. 새 학습 실행을 만든다. 기존 실행은 보존한다.
   옵티마이저와 학습률 일정을 새로 시작한다.
   기존 실행의 에폭을 늘리는 `resume`은 쓰지 않는다.
5. 추가 학습률, 갱신 횟수와 검증 간격을 미리 정한다.
   [공통 검증셋](aihub-110-comparison.md#3-평가와-선택)에서 110 미검출과 101 성능을 함께 확인한다.

## 3. 비교와 완료 조건

[공통 비교 기준](aihub-110-comparison.md)에 따라 2단계 전후를 비교한다.
추가 학습 자체의 효과를 분리하려면 대조 실행을 둔다.
같은 1단계 가중치에서 혼합 데이터로 추가 학습한다.
이때 2단계 설정과 갱신 횟수를 맞춘다.

- [ ] 두 모델의 초기 예측과 가중치 출처를 확인했다.
- [ ] 110 미검출 감소량과 101 성능 변화를 기록했다.
- [ ] 추가 학습 비용과 기존 학습 비용을 구분했다.
- [ ] 1단계 학습 데이터의 분할 간 중복 영향을 보고했다.
