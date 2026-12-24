---
type: record
version: "0.1.0"
tags: [evaluation, inference, libreyolo, code-review]
phase: [2]
sources: ["wiki/specs/evaluation/evaluation-protocol.md", "wiki/specs/evaluation/eval-inference-architecture.md", "wiki/specs/evaluation/qualitative-evaluation.md", "../src/infer/models.py", "../src/infer/pipeline.py", "../src/workflows/detection.py", "../src/eval/pipeline.py", "../src/eval/metrics.py", "../src/eval/comparison.py", "../src/eval/qualitative.py", "wiki/records/experiments/baseline-evaluation-report.md", "../src/eval/detection_comparison.py", "../src/eval/review_results.py", "../tests/scripts/eval/test_eval_configs.py", "wiki/records/experiments/detection-v2-results.md", "wiki/records/datasets/dataset-migration-results.md"]
created: 2026-12-19
updated: 2026-12-24
---

# LibreYOLO 추론·평가 코드 리뷰

> [!note] 갱신됨 (2026-12-20)
> 최초 검토는 `da71b08` 기준이다. 12월 19일에 두 P1 항목을 구현했다.
> `ac3ce23` 기준으로 코드와 실행 기록을 다시 대조했다.
> [혼합·110 전용 v2](baseline-evaluation-report.md#2분할-v2-검증-결과)는 데이터 검사를 마쳤다.
> 당시에는 v2 재평가 전이었다.

> [!note] 갱신됨 (2026-12-24)
> [이미지별 판정 합계](detection-v2-results.md#실행별-합계-재확인)는 평가 32건 모두 저장된 지표와 일치했다.
> [격리 재평가](../datasets/dataset-migration-results.md#4-실행-기록과-복원-검증)에서도 YOLOX-S 한 건의 판정이 일치했다.
> 지연 시간 측정 비용과 미검출 원인은 별도 검토 대상이다.

지금 평가를 준비한다면 [비교 전 확인 사항](#현재-비교-전에-확인할-사항)부터 본다.
수정 결과를 검토한다면 [검증 방법과 통과 기준](#4-유지할-구조와-검증-방법-cb-04-cb-07)을 본다.

멘토링 발췌에는 파일명과 성능 측정값이 없다.
[2절](#2-멘토가-직접-지적한-부분)은 지적을 실제 코드와 대조한 결과다.
[3절](#3-코드-리뷰에서-추가로-발견한-문제)은 검토 중 추가로 찾은 문제다.
다음 평가에 미치는 영향으로 우선순위를 정했다.

## 1. 개선 우선순위

| 우선순위 | 항목 | 현재 판정 | 근거 |
|---|---|---|---|
| P1 | 이전 `test`의 임계값 고정 | 구현 완료. v2에는 별도 test가 없다 | 3.1절 |
| P1 | 다른 표본의 지연 비교 방지 | 구현 완료. 조건을 확인할 수 없으면 지연 비교만 제외한다 | 3.2절 |
| P2 | 중복 타이머와 CUDA 동기화 | 남아 있다. 측정 범위와 비용 확인이 필요하다 | 3.3절 |
| P2 | GPU에서 CPU로 이동하고 NumPy로 변환하는 비용 | 남아 있다. 실제 전송 횟수와 성능 영향은 미측정이다 | 2.1절 |
| P2 | 정성 사례 재선별 시 수기 메모 보존 | 같은 경로에 다시 쓰면 해당 CSV의 메모가 사라질 수 있다 | 3.4절 |
| P3 | 시간 단위와 기준값 상수화 | 제안 단계 | 2.2절 |

### 현재 비교 전에 확인할 사항

1. [체크포인트 선택](baseline-evaluation-report.md#평가에-사용할-체크포인트)에서 모델 ID와 파일 해시를 확인한다.
   모델을 읽을 때 [내부 모듈에 `eval()`을 적용한다](../../../../src/infer/models.py#L186).
   이전 3분할 D-FINE 실행에서 잘못된 학습 모드로 계산한 지표는 무효로 분류했다.
2. [새 평가와 예측 재사용](../../../../src/eval/pipeline.py#L69) 모두 별도 타임스탬프 실행을 만든다.
   재사용할 때 원본 정답 경로와 해시, 예측 해시를 대조한다.
3. [비교 코드](../../../../src/eval/comparison.py#L227)는 완료된 평가 두 건의 분할, 데이터 버전, 클래스와 프로토콜을 대조한다.
   [이미지별 검증](../../../../src/eval/detection_comparison.py)은 TP·FP·FN, 정답 수와 고정 기준 예측 수를 다시 합산한다.
   원본 점수와 정답 ID는 [예측·짝짓기 대조](../../../../src/eval/review_results.py)에서 확인한다.
4. 이 검사는 산출물 사이의 일치 여부를 확인한다. 짝짓기 알고리즘과 COCO 집계 자체의 정확성은 별도로 확인한다.
   기존 3분할 val과 v2 val에 같은 회귀 허용차를 적용하지 않는다.
   [검증 기준](../../specs/evaluation/evaluation-protocol.md#101-회귀-확인)을 따른다.

### 추가 확인 사항 (2026-12-20)

> [!note] 갱신됨 (2026-12-20)
> [비교 도구의 검사 범위](../../specs/evaluation/evaluation-protocol.md#10-비교-규칙)를 확인했다.
> 아래는 재현성 점검 항목이다. v2 성능의 오류 여부는 아직 확인하지 않았다.

| 현재 동작 | 검증할 내용 |
|---|---|
| `metadata_build_hash`는 생성 시각을 포함한다 | 같은 입력과 조건으로 메타데이터를 다시 만들었을 때와 CSV 내용만 바뀌었을 때를 구분한다 |
| 평가 구현 해시는 `metrics.py`를 대상으로 한다 | [추론](../../../../src/infer/models.py)과 [좌표 변환](../../../../src/utils/boxes.py)의 변경도 별도로 대조한다 |
| [지연 비교](../../../../src/eval/comparison.py)는 장비·배치 외에도 준비 횟수, 측정 장수, 분할과 표본 해시를 대조한다 | 정확도 추론의 장비와 배치는 두 실행의 `inference`에서 직접 확인한다 |

후속 개선안은 [메타데이터 생성 기록](../../specs/data/metadata-schema.md#비교할-메타데이터-고정)과
실제 집계에 쓴 표의 내용 해시를 구분하는 것이다.
현재는 데이터셋마다 같은 표를 고정해 사용한다.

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
[지연 측정](../../../../src/infer/pipeline.py#L239)에서
`* 1000.0`으로 초를 밀리초로 바꾼다.
두 곳에 `MILLISECONDS_PER_SECOND = 1_000.0`을 공유할 수 있다.
결과 변수의 `_ms` 표기도 유지한다.

다음 숫자는 리뷰에서 추가로 확인했다.

| 코드 | 현재 의미 | 개선안 |
|---|---|---|
| [GPU 사용률](../../../../src/infer/pipeline.py#L194) | 다른 연산 프로세스가 있거나 GPU 사용률이 10%를 초과하면 사용 중으로 표시한다 | `GPU_BUSY_THRESHOLD_PERCENT`로 이름을 붙인다. 10%를 선택한 근거를 기록한다 |
| [좌표](../../../../src/utils/boxes.py#L30), [점수](../../../../src/infer/models.py#L69), [지연 시간](../../../../src/infer/models.py#L155) | 각각 소수점 아래 2자리, 4자리, 3자리로 반올림한다 | 출력 항목별 정밀도에 이름을 붙인다. 기존 자릿수는 유지한다 |

이미 [추론 설정](../../../../configs/detection.yaml)에서 관리하는 값은 그대로 둔다.

## 3. 코드 리뷰에서 추가로 발견한 문제

### 3.1 이전 3분할 test의 기준값 고정 (CB-06)

최초 검토 때는 `eval.override_best_conf`가 없어도 경고 후 진행했다.
그러면 test에서 F1이 가장 높은 신뢰도를 다시 고를 수 있었다.

현재 [기준값 검사](../../../../src/eval/metrics.py#L575)는 test에서 값이 없으면 중단한다.
[신규 평가](../../../../src/eval/pipeline.py#L259)는 추론 전에 검사한다.
[예측 재사용](../../../../src/eval/pipeline.py#L87)은 원본 실행의 분할을 보고 새 폴더를 만들기 전에 검사한다.
기준값을 제공해도 같은 모델의 val에서 고른 값인지는 실행자가 대조해야 한다.

v2에서는 [통합 val 전체](../../specs/evaluation/evaluation-protocol.md#4-val과-test)를 평가한다.
신뢰도 0.25의 고정 지표, 신뢰도 탐색으로 얻은 최대 F1, COCO AP를 분리해 보고한다.

### 3.2 지연 측정 표본과 장치 대조 (CB-05, CB-06)

최초 검토 때는 지정 분할이 없으면 다른 분할을 사용할 수 있었다.
현재 [표본 선택](../../../../src/workflows/detection.py#L54)은 지정한 정답 파일이 없으면 중단한다.
[측정 코드](../../../../src/infer/pipeline.py#L201)는 파일명 순으로 표본을 선택한다.
`profiling/latency.json`의 `sample_sha256`은 이미지 ID와 파일명 목록의 해시다.
이미지 바이트의 해시는 포함하지 않는다.

[비교 코드](../../../../src/eval/comparison.py#L46)는 장치명, 배치, 준비 횟수, 측정 장수, 분할, 표본 해시를 대조한다.
한 항목이라도 누락되거나 다르면 지연 시간 차이를 산출하지 않는다.
정확도는 나머지 비교 조건이 일치하면 계속 비교한다.
이전 실험의 표본 일치 여부를 소급해서 확정하지 않는다.

### 3.3 공식 지연 측정 안에서 시간을 다시 잰다 (CB-05)

| 결과 | 측정 범위 | 용도 |
|---|---|---|
| [`predictions.json`의 `latency_ms`](../../../../src/infer/models.py#L131) | 모델 호출 시간을 입력 이미지 수로 나눈다. 검출 객체 생성은 제외한다 | 배치 추론 참고 |
| [`profiling/latency.json`](../../../../src/infer/pipeline.py#L234) | 배치 1로 `Detector.predict()` 전체를 잰다. 검출 객체 생성까지 포함한다 | 모델 간 비교 |

CUDA에서는 두 구간의 시작과 끝에 각각 동기화한다.
공식 측정에는 내부 측정 비용도 들어간다.
**개선안**은 공식 측정 때 내부 타이머를 끄는 것이다.
외부 동기화와 파일 읽기 제외 조건은 유지한다.
측정 범위가 달라지면 두 모델을 같은 방식으로 다시 잰다.

### 3.4 같은 경로에 정성 사례를 다시 쓰면 메모가 사라진다 (CB-05)

[`write_cases()`](../../../../src/eval/qualitative.py#L112)는
`review_cause`와 `review_note`를 빈 값으로 쓴다.
같은 출력 경로에 직접 다시 쓰면 `qualitative/cases.csv`를 덮어쓴다.
일반 재평가는 새 실행을 만든다. 수기 메모는 원본 실행 폴더에 남는다.
[FiftyOne 저장 뷰](../../specs/evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)는 시각과 UUID로 연결한다.
이 연결이 CSV 안의 메모를 보존하지는 않는다.
[정성 평가 5절](../../specs/evaluation/qualitative-evaluation.md#5-원인-가설을-기록하고-검증한다)에도 이 동작이 적혀 있다.

현재는 [정성 평가 기록](../../specs/evaluation/qualitative-evaluation.md#5-원인-가설을-기록하고-검증한다)에 실행 ID와 이미지 ID를 함께 남긴다.
다시 선별하기 전에 수기 검토 내용이 보고서에 있는지 확인한다.

**개선안**은 자동 선별 결과를 `cases.csv`에 두는 것이다.
사람이 쓴 내용은 `reviews.csv`에 따로 보존한다.
실행 ID, 이미지 ID, 사례 유형으로 두 파일을 연결한다.
전환 전에 기존 파일의 검토 내용도 옮긴다.

## 4. 유지할 구조와 검증 방법 (CB-04, CB-07)

[추론·평가 구조](../../specs/evaluation/eval-inference-architecture.md)는
공통 예측 형식으로 모델과 평가를 분리한다.
[평가 파이프라인](../../../../src/eval/pipeline.py#L69)은 기존 예측을 다시 읽을 수 있다.
조건별 지표와 정성 사례 선별에는 이 경로를 재사용한다.
3.1절과 3.2절은 [신규·재사용 평가](../../../../tests/scripts/eval/test_eval_configs.py#L56),
[표본 해시](../../../../tests/src/infer/test_inference.py#L24),
[지연 시간 비교](../../../../tests/src/eval/test_evaluation.py#L286) 회귀 사례가 있다.
아래 표는 해당 사례의 확인 기준과 후속 개선안의 통과 기준이다.
3.3절, 2.1절, 2.2절, 3.4절은 아직 제안 단계다.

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
