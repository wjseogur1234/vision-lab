---
type: record
version: "0.0.0-draft.2"
tags: [evaluation, inference, libreyolo, code-review]
phase: [2]
sources: ["wiki/specs/evaluation/evaluation-protocol.md", "wiki/specs/evaluation/eval-inference-architecture.md", "wiki/specs/evaluation/qualitative-evaluation.md", "../src/infer/models.py", "../src/infer/pipeline.py", "../src/workflows/detection.py", "../src/eval/pipeline.py", "../src/eval/metrics.py", "../src/eval/comparison.py", "../src/eval/qualitative.py"]
created: 2026-12-19
updated: 2026-12-19
---

# LibreYOLO 추론·평가 코드 리뷰

> [!note] 갱신됨
> 2026-12-19에 3.1절과 3.2절의 P1 개선안을 구현했다.
> 현재 동작은 [평가 프로토콜](../../specs/evaluation/evaluation-protocol.md)과
> [지연 측정 규격](../../specs/evaluation/eval-inference-architecture.md#54-지연-측정-latencyjson)을 따른다.
> 아래 내용은 변경 전 리뷰 기록이다.

다음 모델 비교 전에 평가 조건부터 확인한다.
특히 `test` 기준값과 지연 측정 표본을 고정한다.
CPU 이동 비용은 측정한 뒤 개선 여부를 정한다.

검토 기준은 `feat/phase2-eval`의 `da71b08`이다.
사용자가 제공한 멘토링 발췌와 코드를 대조했다.
발췌에는 파일명과 성능 측정값이 없다.
아래 코드 위치와 우선순위는 리뷰에서 정했다.
추론·평가 경로만 정적으로 검토했다.
코드 수정, 테스트, 성능 측정은 하지 않았다.

## 1. 개선 우선순위

| 순위 | 시점 | 항목 | 근거 |
|---|---|---|---|
| P1 | 최종 평가 전 | `test`에 검증 기준값 적용을 강제한다 | 추가 발견 3.1절 |
| P1 | 지연 시간 비교 전 | 측정 표본과 장치가 같은지 확인한다 | 추가 발견 3.2절 |
| P2 | 성능 개선 전 | 중복 측정과 CUDA 동기화를 점검한다 | 추가 발견 3.3절 |
| P2 | 측정 범위 확정 후 | CPU 이동과 NumPy 변환 비용을 비교한다 | 직접 지적 2.1절 |
| P2 | 정성 사례 재선별 전 | 사람이 쓴 검토 기록을 보존한다 | 추가 발견 3.4절 |
| P3 | 관련 코드 정리 시 | 단위와 판단 기준을 이름으로 드러낸다 | 직접 지적 2.2절 |

## 2. 멘토가 직접 지적한 부분

### 2.1 CPU 이동과 NumPy 변환 (CB-01, CB-02)

멘토는 33분 46초부터 34분 22초까지 변환 필요성을 짚었다.
[`_extract_detections()`](../../../../src/infer/models.py#L53)는
이미지마다 검출 상자가 있으면 다음 코드를 실행한다.

```python
xyxy_arr = boxes.xyxy.detach().cpu().numpy()
conf_arr = boxes.conf.detach().cpu().numpy()
cls_arr = boxes.cls.detach().cpu().numpy()
```

[모델 호출](../../../../src/infer/models.py#L121) 때 이미 클래스와 신뢰도 조건을 넘긴다.
이후 Python 반복문이 클래스와 좌표를 확인한다.
[좌표 변환 함수](../../../../src/utils/boxes.py#L12)는 각 값을 `float`으로 읽는다.
이 경로에서 NumPy 배열은 필수가 아니다.
최종 [예측 객체](../../../../src/infer/schema.py)에는 Python 값이 필요하다.

> [!question] 실제로 GPU에서 CPU로 몇 번 전송하는가?
> 세 필드의 장치는 측정하지 않았다.
> 이미 CPU에 있으면 장치 간 복사는 없다.
> GPU에 있으면 `.tolist()`도 CPU로 값을 옮긴다.

**개선안**으로 각 필드에 `.detach().tolist()`를 먼저 비교한다.
GPU 전송이 병목이면 세 필드를 합치는 방안도 비교한다.
이때 자료형 변환과 `torch.cat()`의 할당 비용도 포함한다.
클래스 검사, 좌표 자르기, 점수 정렬은 유지한다.

### 2.2 의미가 드러나지 않는 숫자 (CB-03)

멘토가 34분 22초에 짚은 값은 곱셈의 `1000`이다.
[모델 호출](../../../../src/infer/models.py#L131)과
[지연 측정](../../../../src/infer/pipeline.py#L234)에서
`* 1000.0`으로 초를 밀리초로 바꾼다.
두 곳에 `MILLISECONDS_PER_SECOND = 1_000.0`을 공유할 수 있다.
결과 변수의 `_ms` 표기도 유지한다.

다음 숫자는 리뷰에서 추가로 확인했다.

| 코드 | 현재 의미 | 개선안 |
|---|---|---|
| [GPU 사용률](../../../../src/infer/pipeline.py#L191) | 다른 연산 프로세스가 있거나 GPU 사용률이 10%를 초과하면 사용 중으로 표시한다 | `GPU_BUSY_THRESHOLD_PERCENT`로 이름을 붙인다. 10%를 선택한 근거를 기록한다 |
| [좌표](../../../../src/utils/boxes.py#L30), [점수](../../../../src/infer/models.py#L69), [지연 시간](../../../../src/infer/models.py#L155) | 각각 소수점 아래 2자리, 4자리, 3자리로 반올림한다 | 출력 항목별 정밀도에 이름을 붙인다. 기존 자릿수는 유지한다 |

이미 [추론 설정](../../../../configs/detection.yaml)에서 관리하는 값은 그대로 둔다.

## 3. 코드 리뷰에서 추가로 발견한 문제

### 3.1 최종 평가에서 기준값을 다시 고를 수 있다 (CB-06)

> [!warning] 모순
> [평가 프로토콜 4절](../../specs/evaluation/evaluation-protocol.md#4-val과-test)은
> `test` 전에 기준값을 확정하도록 한다.
> [평가 코드](../../../../src/eval/pipeline.py#L237)는
> `eval.override_best_conf`가 없어도 경고 후 계속한다.
> 이 동작은 [6.2절](../../specs/evaluation/evaluation-protocol.md#62-기준값)에도 적혀 있다.

값이 없으면 [스윕 코드](../../../../src/eval/metrics.py#L473)가
현재 분할에서 F1이 가장 높은 기준값을 고른다.
이 경우 `test`의 `best_conf` 지표에 선택 편향이 생긴다.
공통 기준 지표와 COCO AP는 별도로 계산한다.

**개선안**은 누락 시 평가를 중단하는 것이다.
새 실행은 추론 전에 설정의 분할을 검사한다.
기존 실행은 [실행 기록](../../../../src/eval/pipeline.py#L200)의 분할을 검사한다.
실행 상태를 바꾸기 전에 검사를 마친다.

### 3.2 다른 표본으로 잰 지연 시간을 비교할 수 있다 (CB-05, CB-06)

[지연 측정 코드](../../../../src/workflows/detection.py#L66)는
지정한 분할 파일이 없으면 추론 분할 파일을 쓴다.
예를 들어 `val.json`이 없으면 `test`로 측정할 수 있다.
[비교 코드](../../../../src/eval/comparison.py#L103)는
두 지연 결과가 있으면 측정 조건을 따로 대조하지 않는다.
기존 실행에서 표본이 바뀌었는지는 확인하지 않았다.

**개선안**은 지정 파일이 없을 때 측정을 중단하는 것이다.
`latency.json`에 실제 분할과 표본 목록의 해시를 남긴다.
장치, 배치, 준비 횟수, 표본 수와 해시를 비교한다.
조건이 다르거나 확인할 수 없으면 지연 비교를 제외한다.
제외 사유를 남기고 정확도 비교는 별도로 판단한다.

### 3.3 공식 지연 측정 안에서 시간을 다시 잰다 (CB-05)

| 결과 | 측정 범위 | 용도 |
|---|---|---|
| [`predictions.jsonl`의 `latency_ms`](../../../../src/infer/models.py#L119) | 모델 호출 시간을 입력 이미지 수로 나눈다. 검출 객체 생성은 제외한다 | 배치 추론 참고 |
| [`latency.json`](../../../../src/infer/pipeline.py#L228) | 배치 1로 `Detector.predict()` 전체를 잰다. 검출 객체 생성까지 포함한다 | 모델 간 비교 |

CUDA에서는 두 구간의 시작과 끝에 각각 동기화한다.
공식 측정에는 내부 측정 비용도 들어간다.
**개선안**은 공식 측정 때 내부 타이머를 끄는 것이다.
외부 동기화와 파일 읽기 제외 조건은 유지한다.
측정 범위가 달라지면 두 모델을 같은 방식으로 다시 잰다.

### 3.4 정성 사례를 다시 고르면 검토 기록이 사라진다 (CB-05)

[`write_cases()`](../../../../src/eval/qualitative.py#L142)는
`review_cause`와 `review_note`를 빈 값으로 쓴다.
같은 폴더에서 다시 실행하면 `cases.csv`를 덮어쓴다.
[정성 평가 5절](../../specs/evaluation/qualitative-evaluation.md#5-원인-가설을-기록하고-검증한다)에도 이 동작이 적혀 있다.

**개선안**은 자동 선별 결과를 `cases.csv`에 두는 것이다.
사람이 쓴 내용은 `reviews.csv`에 따로 보존한다.
실행 ID, 이미지 ID, 사례 유형으로 두 파일을 연결한다.
전환 전에 기존 파일의 검토 내용도 옮긴다.

## 4. 유지할 구조와 검증 방법 (CB-04, CB-07)

[추론·평가 구조](../../specs/evaluation/eval-inference-architecture.md)는
공통 예측 형식으로 모델과 평가를 분리한다.
[평가 파이프라인](../../../../src/eval/pipeline.py#L72)은 기존 예측을 다시 읽을 수 있다.
조건별 지표와 정성 사례 선별에는 이 경로를 재사용한다.
이번 개선은 위에서 확인한 함수에 한정한다.

아래 표는 수정 후 적용할 검증 계획이다.
[추론 테스트](../../../../tests/src/infer/test_inference.py)와
[평가 테스트](../../../../tests/src/eval/test_evaluation.py)에 회귀 사례를 추가한다.

| 대상 | 검증 방법 | 통과 기준 |
|---|---|---|
| 3.1 기준값 | 신규 실행과 기존 실행에 가짜 `test` 입력을 준다. 기준값 누락과 지정 두 경우를 확인한다 | 누락 시 추론과 기록 변경이 없다. 지정 시 `best_conf.source=val_fixed`이고 값이 해당 모델의 `val` 기준값과 같다 |
| 3.2 측정 조건 | `val.json` 누락과 장치·표본 해시 불일치를 각각 재현한다 | 다른 분할로 대체하지 않는다. 조건 불일치 시 지연 차이를 출력하지 않는다 |
| 3.3 측정 범위 | 타이머와 동기화 함수를 대역으로 바꾼다. 공식 측정과 일반 추론을 각각 호출한다 | 공식 측정은 전후에 한 번씩 동기화한다. 일반 추론은 기존 참고값을 기록한다 |
| 2.1 출력 일치 | 같은 검출 결과로 빈 상자, 제외 클래스, 경계 밖 좌표, 동점 점수를 비교한다 | 변경 전후 범주, 좌표, 점수, 검출 순서가 같다 |
| 2.2 숫자 | 1초를 변환한다. 다른 프로세스 없이 사용률 10%와 11%를 입력한다 | 1,000ms가 나온다. 사용 중 표시는 각각 거짓과 참이다. 출력 정밀도는 같다 |
| 3.4 검토 기록 | 검토 내용을 입력한 뒤 선별 조건을 바꿔 다시 실행한다 | 목록에서 빠진 사례의 기록도 남는다. 다른 실행의 사례와 섞이지 않는다 |

성능 비교는 [평가 프로토콜 9절](../../specs/evaluation/evaluation-protocol.md#9-지연-시간)을 따른다.
같은 가중치와 RTX 5070 Ti에서 배치 1로 측정한다.
준비 추론 20회 후 파일명 순으로 `val` 앞 200장을 쓴다.
파일 읽기를 제외하고 평균, p50, p95를 ms로 기록한다.
배치 16의 전체 처리량은 초당 이미지 수로 따로 기록한다.
타이머 변경과 변환 변경은 한 번에 하나씩 비교한다.
반복 측정의 편차와 출력 일치를 함께 확인한다.
차이가 편차 안에 있으면 속도 개선 판단을 보류한다.
