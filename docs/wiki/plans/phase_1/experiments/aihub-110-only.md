---
type: plan
version: "0.0.0-draft.3"
status: 대기
tags: [aihub-110, training, person-detection]
phase: [0, 1, 2]
sources: ["wiki/plans/phase_1/experiments/aihub-110-comparison.md", "wiki/records/datasets/aihub-110-child-zone.md", "wiki/plans/phase_0/data/dataset-split-plan.md", "wiki/plans/phase_1/experiments/aihub-110-mixed.md", "wiki/records/experiments/baseline-evaluation-report.md", "wiki/specs/evaluation/evaluation-protocol.md"]
created: 2026-12-15
updated: 2026-12-20
---

# AI Hub 110 단독 학습

EXP-01은 110 학습 이미지만 사용한다.
[공통 비교 기준](aihub-110-comparison.md)의 EXP-04와 비교한다.

> [!question] 가설
> 같은 학습량에서 110 단독 학습이 101 단독 학습보다
> 어린이 보호구역의 보행자를 덜 놓치는가?

## 1. 데이터 준비

> [!note] 갱신됨 (2026-12-20)
> 기존 실험안의 학습 후보는 **혼합 train에서 출처가 110인 9,842장**이다.
> 별도 110 전용 v2 train 70,000장은 검수용으로 관리한다.
> 이 계획은 학습량을 늘리는 변형과 구분한다. EXP-01은 아직 실행하지 않았다.

[110 원본](../../../records/datasets/aihub-110-child-zone.md)에서 이미지와 라벨이 연결된 프레임은 111,300장이다.
첫 실험안은 [기존 혼합 분할](../../phase_0/data/dataset-split-plan.md)의 영상당 38장을 유지한다.
[혼합 v2 목록](../../../../../data/processed/detect-person-all-640-2split-v2/manifest.csv)의 110 행을 기준으로 한다.

| 110 구간 | 이미지 | 배경 이미지 | 용도 |
|---|---:|---:|---|
| 혼합 v2 train | 9,842 | 354 | 학습 입력 후보 |
| 혼합 v2 val | 3,876 | 158 | 110 구간과 배경 오검출 비교 |
| 별도 110 전용 v2 val | 27,389 | 0 | 추가 검증 |

기존 val 2,128장과 test 2,128장을 합쳐 4,256장이 됐다.
이 중 380장을 제외해 혼합 v2의 110 검증 이미지 3,876장을 확정했다.
[촬영 묶음 제외 기준](../../../records/experiments/baseline-evaluation-report.md#제외-기준과-한계)을 따른다.

1. 혼합 train의 110 행을 골라 원본 파일명과 COCO 이미지 ID를 대조한다.
2. 해당 사람 상자와 배경 이미지를 유지한다. 원본 혼합 데이터는 변경하지 않는다.
3. 학습 목록에 101 이미지가 없는지 확인한다.
4. 학습·검증 간 영상과 촬영 묶음의 중복을 확인한다.

## 2. 학습과 비교

- [D-FINE 설정](../../../../../configs/train/model/dfine-s.yaml)은 D-FINE의 COCO 가중치를 쓴다.
- [P2 설정](../../../../../configs/train/model/yolo9_p2-s.yaml)은 YOLO9-S에서 가중치를 옮긴다.
  P2 검출층은 새로 학습한다.
- 각 모델의 초기 상태를 A·[B](aihub-110-mixed.md)·EXP-04에 똑같이 적용한다.
- 110 검증 결과를 EXP-04와 비교한다.
  혼합 v2의 110 배경 158장 중 오검출이 한 번이라도 발생한 장수를 따로 센다.
  110 전용 v2의 배경 오검출률은 산출 불가로 표시한다.

## 3. 완료 조건

- [ ] 두 모델의 110·101 검증 지표와 실행 ID를 기록했다.
- [ ] EXP-04 대비 미검출 증감과 배경 오검출을 확인했다.
- [ ] 같은 영상에서 반복된 실패를 영상별로 묶어 검토했다.

프레임을 늘리는 실험은 별도로 진행한다.
이때 학습 영상에서만 추출 간격을 바꾼다.
검증 영상과 평가 조건은 그대로 둔다.
