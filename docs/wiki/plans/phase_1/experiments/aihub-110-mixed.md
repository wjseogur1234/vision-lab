---
type: plan
version: "0.1.0"
status: 대기
tags: [aihub-110, sampling, person-detection]
phase: [0, 1, 2]
sources: ["wiki/plans/phase_1/experiments/aihub-110-only.md", "wiki/plans/phase_0/data/dataset-split-plan.md", "wiki/plans/phase_1/experiments/aihub-110-comparison.md", "wiki/records/experiments/baseline-evaluation-report.md", "wiki/specs/evaluation/evaluation-protocol.md", "wiki/records/experiments/baseline-comparison-e50.md", "../data/registry/datasets.yaml"]
created: 2026-12-15
updated: 2026-12-24
---

# AI Hub 110 중심 혼합 학습

EXP-02는 110과 101을 처음부터 함께 학습한다.
[방법 A](aihub-110-only.md)와 같은 초기 가중치를 쓴다.

> [!question] 가설
> 101의 다양한 배경을 섞으면 110의 재현율을 유지하면서
> 배경 오검출을 줄일 수 있는가?

> [!note] 갱신됨 (2026-12-20)
> 70대 30은 EXP-02의 제안 비율이다. 실제 학습은 대기 중이다.
> [기존 학습](../../../records/experiments/baseline-comparison-e50.md)은 원래 혼합 train을 사용했다.

## 1. 혼합 비율

[혼합 v2 표준본](../../../../../data/processed/full/multisource-person-long640-filtered-s2-v1.dvc)의
`multisource`는 여러 출처를 합쳤다는 뜻이다.
학습 중 출처별 투입 비율은 EXP-02의 별도 설정이다.

[기존 혼합 학습](../../phase_0/data/dataset-split-plan.md)은 70,169장 중 110이 9,842장이다.
나머지 60,327장은 101이다. 110의 비중은 약 14%다.
혼합 v2도 이 train을 유지한다.
첫 실험의 목표는 **이미지 투입 횟수 중 110의 비율 70%**다.
같은 이미지를 두 번 쓰면 투입은 2회, 고유 이미지는 1장이다.
따라서 원본 목록의 14%와 학습 중의 70%는 분모가 다르다.

| 출처 | 목표 비율 | 10,000회 투입 예시 |
|---|---:|---:|
| 110 | 70% | 7,000회 |
| 101 | 30% | 3,000회 |

예를 들어 총 20,000회를 투입하면 110에 14,000회를 배정한다.
9,842장을 한 번씩 쓰고 다시 섞어 4,158장을 더 뽑는다.
중복을 제거하면 목표 비율과 총 학습량이 모두 달라진다.

## 2. 표본 추출 절차

1. [공통 비교 기준](aihub-110-comparison.md)에 따라 두 출처의 train 목록을 분리한다.
2. A와 같은 총 투입 횟수에 0.7을 곱한다.
   반올림한 값을 110에 배정한다. 나머지는 101에 배정한다.
3. 출처별로 목록을 섞고 순서대로 뽑는다.
   한 목록을 모두 쓰면 다시 섞는다.
   두 출처의 표본을 합친 뒤 학습 순서를 섞는다.
4. 학습기가 표본의 반복 횟수를 유지하는지 확인한다.
   실제 투입 비율과 고유 이미지 수를 출처별로 기록한다.
   표본 추출 기능은 구현 여부를 확인한 뒤 적용한다.
5. 검증에는 [공통 v2 목록](aihub-110-comparison.md#3-평가와-선택)을 그대로 쓴다.
   70대 30 비율은 학습 표본 추출에만 적용한다.
   혼합 v2에서 출처별 차이를 확인한다. 110 전용 v2는 별도로 보고한다.

## 3. 결과 해석과 완료 조건

A와 비교하면 같은 학습량에서 110 일부를 101로 바꾼 효과를 볼 수 있다.
EXP-00은 기존 성능을 확인하는 참고값이다.
같은 v2 검증 목록을 써도 EXP-00과 총 학습량이 다를 수 있다.

- [ ] 두 모델의 실제 투입 횟수와 출처별 배경 비율을 확인했다.
- [ ] A 대비 110 미검출과 배경 오검출 증감을 기록했다.
- [ ] 101의 성능 변화와 110 이미지 반복 횟수를 기록했다.
- [ ] 비율을 추가로 실험할 때 고정할 조건을 명시했다.
