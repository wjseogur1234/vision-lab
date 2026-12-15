---
type: plan
version: "0.0.0-draft.2"
status: 대기
tags: [aihub-110, training, person-detection]
phase: [0, 1, 2]
sources: ["wiki/plans/phase_1/experiments/aihub-110-comparison.md","wiki/records/datasets/aihub-110-child-zone.md","wiki/plans/phase_0/data/dataset-split-plan.md","wiki/plans/phase_1/experiments/aihub-110-mixed.md"]
created: 2026-12-15
updated: 2026-12-15
---

# AI Hub 110 단독 학습

EXP-01은 110 학습 이미지만 사용한다.
[공통 비교 기준](aihub-110-comparison.md)의 EXP-04와 비교한다.

> [!question] 가설
> 같은 학습량에서 110 단독 학습이 101 단독 학습보다
> 어린이 보호구역의 보행자를 덜 놓치는가?

## 1. 데이터 준비

[110 원본](../../../records/datasets/aihub-110-child-zone.md)에서 이미지와 라벨이 연결된 프레임은 111,300장이다.
첫 실험은 [기존 분할](../../phase_0/data/dataset-split-plan.md)의 영상당 38장을 유지한다.

| 분할 | 중복 정리 전 이미지 | 이 중 배경 이미지 | 용도 |
|---|---:|---:|---|
| train | 9,842 | 354 | 중복 정리 후 학습 |
| val | 2,128 | 94 | 후보 비교 |
| test | 2,128 | 91 | 최종 평가용으로 보존 |

1. 혼합 데이터의 학습 목록에서 출처가 110인 행을 고른다.
2. 공통 기준에 따라 분할 간 중복을 제거한다.
3. 이미지 ID로 COCO 라벨을 연결한다.
   보행자 상자가 없는 배경 이미지도 유지한다.
4. 영상별 장수와 촬영 묶음의 분할을 확인한다.
   학습 목록에 101 이미지가 없는지 검사한다.

## 2. 학습과 비교

- [D-FINE 설정](../../../../../configs/train/model/dfine-s.yaml)은 D-FINE의 COCO 가중치를 쓴다.
- [P2 설정](../../../../../configs/train/model/yolo9_p2-s.yaml)은 YOLO9-S에서 가중치를 옮긴다.
  P2 검출층은 새로 학습한다.
- 각 모델의 초기 상태를 A·[B](aihub-110-mixed.md)·EXP-04에 똑같이 적용한다.
- 110 검증 결과를 EXP-04와 비교한다.
  배경 94장 중 오검출이 한 번이라도 발생한 장수를 따로 센다.

## 3. 완료 조건

- [ ] 두 모델의 110·101 검증 지표와 실행 ID를 기록했다.
- [ ] EXP-04 대비 미검출 증감과 배경 오검출을 확인했다.
- [ ] 같은 영상에서 반복된 실패를 영상별로 묶어 검토했다.

프레임을 늘리는 실험은 별도로 진행한다.
이때 학습 영상에서만 추출 간격을 바꾼다.
검증 영상과 평가 조건은 그대로 둔다.
