---
type: glossary
version: "0.2.2"
tags: [glossary, person-detection, dataset, training, inference, evaluation]
sources:
  - wiki/specs/evaluation/qualitative-evaluation.md
  - wiki/specs/data/dataset-identity.md
  - wiki/records/datasets/dataset-migration-results.md
  - ../configs/detection.yaml
  - wiki/overview.md
  - wiki/records/datasets/aihub-101-cctv.md
  - wiki/specs/data/raw-manifest.md
  - wiki/plans/phase_0/data/dataset-split-plan.md
  - wiki/specs/adr/adr-0005-processed-dataset-names.md
  - wiki/specs/adr/adr-0008-resized-ssd-training-copy.md
  - wiki/specs/training/training-logging-design.md
  - wiki/specs/tracking/experiment-classification-log-design.md
  - wiki/plans/phase_1/baseline/baseline-spec.md
  - wiki/plans/phase_2/evaluation/evaluation-spec.md
  - wiki/specs/tracking/mlflow-tracking-spec.md
  - wiki/specs/evaluation/evaluation-protocol.md
  - wiki/specs/evaluation/eval-inference-architecture.md
  - wiki/records/libreyolo/libreyolo-metrics.md
  - wiki/specs/data/metadata-schema.md
  - wiki/plans/phase_2/evaluation/error-analysis-strategy.md
created: 2026-12-12
updated: 2026-12-29
---

# vision-lab 용어집

같은 이름이 다른 대상을 가리킬 때는 그 값이 나온 파일부터 확인한다.

| 확인 중인 내용 | 관련 용어 |
|---|---|
| 원본 라벨의 7, COCO의 1, 모델의 0이 같은 사람을 뜻하는 이유 | [검출 대상과 라벨](#검출-대상과-라벨) |
| `person` 데이터셋과 `-2split-v2` 접미사 | [가공 데이터셋](#가공-데이터셋) · [데이터 분할](#데이터-분할) |
| 실행 ID, 재개, 최고 가중치 | [학습과 실험 기록](#학습과-실험-기록) · [모델 비교](#모델-비교) |
| 신뢰도, 상자 겹침, 중복 검출 | [추론과 짝짓기](#추론과-짝짓기) |
| 결과 해석과 오류 원인 | [평가 방법](#평가-방법) · [평가 지표](#평가-지표) · [조건별 평가와 오류 분석](#조건별-평가와-오류-분석) |
| 정상 신호 주기의 오경보와 특이도 | [최종 솔루션의 알람 평가](#최종-솔루션의-알람-평가) |

## 검출 대상과 라벨

**보행자 검출 (person detection)**\
CCTV의 각 프레임에서 사람의 위치를 찾는 과제다.
한 사람을 여러 프레임에 걸쳐 추적하지 않는다.

**사람 클래스 (`person`)**\
보행자 검출에서 학습과 평가에 쓰는 단일 클래스다.
AI Hub 101의 ‘보행자’와 110의 `person`을 합친다.

**범주 ID와 클래스 번호**\
AI Hub 101의 보행자 범주 ID는 7이다.
가공한 COCO에서는 범주 ID 1, 모델에서는 클래스 번호 0이다.

**라벨 (label)**\
이미지에 표시한 정답 정보다.
보행자 검출 라벨은 사람 클래스와 경계 상자로 구성된다.

**경계 상자 (bounding box, Bbox)**\
한 사람의 위치와 크기를 나타내는 직사각형이다.
정답 상자와 예측 상자가 있다.

**정답 상자 (ground truth, GT)**\
학습과 평가에서 정답으로 쓰는 사람 상자다.

**양성 이미지 (positive image)**\
유효한 사람 정답 상자가 1개 이상인 이미지다.
정답 상자가 10개여도 양성 이미지는 1장이다.

**배경 이미지 (음성 이미지, negative image)**\
라벨이 연결된 이미지 중 유효한 사람 정답 상자가 0개인 이미지다.
실제 사람이 있어도 상자가 모두 누락되면 배경으로 집계된다.\
_피할 표현_ 사람이 없는 이미지

[101 원본 범주](records/datasets/aihub-101-cctv.md#32-클래스) · [라벨 변환](plans/phase_0/data/dataset-split-plan.md#53-라벨-변환) · [클래스 대응](specs/evaluation/evaluation-protocol.md#31-class-대응) · [라벨 누락 사례](plans/phase_2/evaluation/error-analysis-strategy.md#11-확인한-대표-실패비교-사례)

## 데이터 분할

**원본 대응표 (raw manifest)**\
원본 이미지·영상과 라벨의 연결 상태를 적은 표다.
짝이 없거나 여러 개인 항목도 포함한다.

**원본 분할 (source split)**\
AI Hub가 배포할 때 정한 구분이다.
원본의 `Validation`과 프로젝트의 `val`은 구성이 다르다.

**분할 (split)**\
프로젝트에서 용도별로 나눈 이미지 집합이다.
학습은 `train`, 검증은 `val`을 쓴다.
기존 3분할에만 별도 `test`가 있다.
`-2split`은 기존 train을 유지하고 val과 test를 합친 버전이다.
`-2split-v2`는 통합 val에서 학습 영상과 연결된 촬영 묶음을 제외했다.

**분할 안 (split plan)**\
장소나 촬영 묶음을 분할별로 배정한 목록이다.
목표 비율의 기준은 양성 이미지 수다.

**장소 단위 분할**\
AI Hub 101에서 장소별로 이미지를 나누는 방식이다.
같은 장소의 모든 카메라는 한 분할에 속한다.

**촬영 묶음 (capture group)**\
AI Hub 110에서 촬영 일시가 분 단위까지 같은 영상 묶음이다.
같은 묶음의 A·B 카메라 영상은 한 분할에 속한다.

**영상당 표본 수 (K)**\
AI Hub 110 영상 한 편에서 고르게 뽑을 프레임 수다.
혼합 데이터셋에서는 영상당 최대 38장을 뽑는다.\
_피할 표현_ 프레임 간격

[원본 대응표](specs/data/raw-manifest.md) · [101 분할](plans/phase_0/data/dataset-split-plan.md#4-분할-절차) · [110 분할](plans/phase_0/data/dataset-split-plan.md#61-촬영-묶음-단위-분할) · [프레임 표본 추출](plans/phase_0/data/dataset-split-plan.md#62-프레임-샘플링)

## 가공 데이터셋

**원본 데이터셋 (raw dataset)**\
AI Hub가 배포한 이미지·영상과 라벨의 묶음이다.
101과 110은 서로 다른 원본 데이터셋이다.

**가공 데이터셋 (processed dataset)**\
원본에서 학습·평가용으로 선별한 이미지와 라벨의 묶음이다.
분할마다 이미지와 정답 상자를 COCO JSON에 기록한다.

**`person` 클래스와 이전 폴더 이름**\
클래스 `person`은 출처와 관계없이 사람을 뜻한다.
이전 폴더 `person`은 AI Hub 101의 3분할 별칭이다.
`person-2split`은 같은 출처의 2분할 별칭이다.

### 표준 이름 읽기

`multisource-person-long640-filtered-s2-v1`은 [기본 평가 설정](../../configs/detection.yaml)에 쓰는 이름이다.

| 표기 | 뜻 |
|---|---|
| `aihub101`, `aihub110` | 출처 한 곳을 사용한다. |
| `multisource` | 여러 출처를 합쳤다. 현재 혼합본은 101 시내도로와 110 어린이 보호구역을 포함한다. |
| `person`, `frames` | 사람 검출용 데이터와 추출 프레임을 구분한다. |
| `100k` | 목표 표본 수가 10만 장이다. 실제 장수는 필터링 후 달라질 수 있다. |
| `long640` | 저장 이미지의 긴 변이 최대 640픽셀이다. 1920×1080은 640×360으로 줄인다. 320×240은 그대로 둔다. |
| `filtered`, `reviewed` | 선별한 구성과 검수 결과를 반영한 구성을 구분한다. |
| `s2`, `s3` | 2분할은 학습·검증, 3분할은 학습·검증·시험이다. `location`은 장소 단위 배정이다. |
| `v1` | 같은 출처·대상·구성의 첫 릴리스다. 이전 이름의 번호와 다를 수 있다. |

**데이터셋 식별자와 지문**\
`dataset_id`는 출처와 대상을 묶은 이름이다.
릴리스 키는 프로필·데이터셋 ID·구성·버전을 합친 조회 키다.
UID는 확정된 데이터 한 벌을 식별한다.
별칭은 이전 이름에서 같은 UID를 찾을 때 쓴다.
지문은 이미지·라벨·분할이 같은지 대조하는 값이다.
[등록 목록](../../data/registry/datasets.yaml)에서 출처는 `source_ids`, 전체 지문은 `dataset_digest`로 확인한다.

### 이전 이름 읽기

**혼합 데이터셋 (`detect-person-all`)**\
AI Hub 101의 이미지와 110의 영상 프레임을 합친 데이터셋이다.
두 출처의 이미지는 원래 해상도를 유지한다.

**표본 데이터셋 (`-mini`)**\
동작 확인을 위해 이미지 수를 줄인 데이터셋이다.
기존 `person-mini`와 `detect-person-all-mini`는 각각 전체의 약 6.5%였다.
확인용 표본은 필요할 때 [다시 만든다](../../README.md#원본에서-새로-만들기).

**해상도 축소본 (`detect-person-all-640`)**\
혼합 데이터셋의 이미지와 상자를 640×360에 맞춰 줄인 복사본이다.
이미지 수와 분할은 그대로다.\
_피할 표현_ `-mini`와 `-640`을 통틀어 ‘축소본’

[데이터셋 구성](overview.md#43-저장-방식) · [이름과 버전](specs/data/dataset-identity.md#2-이름을-정하는-규칙) · [이전 이름 대응표](records/datasets/dataset-migration-results.md#1-이전-이름과-현재-폴더) · [혼합 데이터셋](plans/phase_0/data/dataset-split-plan.md#64-detect-person-all-구성) · [해상도 축소본](specs/adr/adr-0008-resized-ssd-training-copy.md)

## 학습과 실험 기록

**스모크 학습 (smoke)**\
학습과 결과 저장이 끝까지 되는지 확인하는 짧은 학습이다.
정식 성능 비교에서 제외하며 로컬에만 기록한다.

**실험 (MLflow Experiment)**\
기본값은 같은 작업과 데이터셋을 사용한 실행의 묶음이다.
[기본 이름](specs/tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)은 `<작업>_<데이터셋 약칭>`이다.
예를 들어 `eval_110-f1`의 `f1`은 필터링한 2분할 데이터셋 v1을 가리킨다.
실험에는 별도 버전 번호를 붙이지 않는다.
모델과 변형은 태그로, 학습 조건은 파라미터로 확인한다.

**실행 (Run)**\
학습·스모크·추론·평가·비교 한 건을 기록하는 단위다.
`kind`로 실행 종류를, `splits`로 사용한 분할을 확인한다.
학습 중 검증은 같은 실행에 남긴다. 기존 가중치로 다시 평가하면 새 실행을 만든다.

**실행명 (Run Name)**\
로컬 `run_name`은 한국 시각 `YYYY-MM-DD-HH-MM-SS-ffffff`다.
작업 폴더명으로 이 값을 쓴다. MLflow는 시각 뒤에 모델 키를 붙인다.
FiftyOne의 [저장 뷰](specs/evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)는 모델·체크포인트·판정으로 찾는다. 실행 시각과 MLflow 주소는 뷰 설명에서 확인한다.

**실행 ID (Run ID)**\
로컬 `run.json`의 `run_id`는 실행마다 부여한 UUID다.
MLflow에서 발급한 ID는 `mlflow.run_id`에 기록한다.
[실행명과 ID](specs/tracking/mlflow-tracking-spec.md#4-run-이름-규칙)를 구분한다.

**시도 (attempt)**\
학습을 시작하거나 재개한 뒤 멈출 때까지의 구간이다.
학습을 한 번 중단한 뒤 재개하면 실행 1건에 시도 2회다.

**재개 (resume)**\
중단한 학습의 상태를 복원해 같은 실행을 잇는 일이다.
가중치만 가져와 다른 조건으로 학습하면 새 실행이다.

**태그 (tag)**\
실행의 목적이나 출처를 구분하는 표지다.
모델과 데이터셋이 같아도 변경 대상을 태그로 구분할 수 있다.

**데이터셋 출처 (`dataset_source`)**\
가공 데이터셋의 원본 폴더 이름을 담은 태그다.
혼합 데이터셋에는 101과 110의 출처가 함께 들어간다.

[실행과 시도](specs/training/training-logging-design.md#실행-식별) · [실험과 실행의 구분](specs/tracking/experiment-classification-log-design.md#3-experiment-and-run-lifecycle-policy) · [출처 태그](specs/tracking/mlflow-tracking-spec.md#52-필수-tags)

## 모델 비교

**기준선 (baseline)**\
기준 모델과 학습·평가 조건을 묶은 비교 기준이다.
`baseline`은 학습 목적을 나타내는 이름으로도 쓰인다.

**기준 모델 (`current_best`)**\
같은 평가 조건에서 비교한 뒤 기준선에 쓰기로 정한 모델이다.
기준 모델은 한 번에 1개만 지정한다.\
_피할 표현_ 최고 체크포인트, 초기 가중치

**기준 가중치 (`initial_baseline`)**\
프로젝트 데이터로 학습하기 전의 비교용 가중치다.
P2는 전용 기준 가중치가 없다. 학습한 YOLO9-S와 성능을 비교한다.

**파인튜닝 (fine-tuning)**\
기존 가중치에서 시작해 보행자 검출 데이터로 더 학습하는 과정이다.

**학습 가중치 (`finetuned`)**\
프로젝트 데이터로 파인튜닝한 모델의 가중치다.
같은 구조의 기준 가중치가 있으면 파인튜닝 전후를 비교한다.

**후보 모델 (`candidate`)**\
개선 실험에서 기준 모델과 비교할 새 모델이다.

**체크포인트 (checkpoint)**\
특정 학습 시점에 저장한 모델 상태다.
최고 검증 성능을 기록한 시점과 마지막 시점은 다를 수 있다.

**최고 체크포인트 (`best.pt`)**\
한 번의 학습에서 검증 mAP50-95가 가장 높았던 시점의 가중치다.
학습을 연장하면 이 파일이 바뀔 수 있다.

**평가용 최고 체크포인트 (`best-epoch-0050.pt`)**\
기존 혼합 학습의 첫 50에폭 내 최고점이다.
`0050`은 선택 구간의 끝이다. 실제 최고 에폭은 모델마다 다르다.
50에폭 종료본은 `last-epoch-0050.pt`다.
[체크포인트별 사용처](plans/phase_1/baseline/baseline-spec.md#3-학습-조건과-평가용-가중치)를 확인한다.

[기준선 정의](plans/phase_1/baseline/baseline-spec.md#1-용어) · [모델 역할](specs/evaluation/evaluation-protocol.md#2-모델-역할) · [가중치 비교 쌍](specs/evaluation/evaluation-protocol.md#3-평가-대상)

## 추론과 짝짓기

**추론 (inference)**\
모델이 이미지에서 사람의 위치와 신뢰도를 예측하는 과정이다.
정답 상자가 없는 이미지에도 적용할 수 있다.

**검출 결과 (detection)**\
모델이 사람 한 명으로 예측한 상자, 클래스, 신뢰도의 묶음이다.

**이미지별 예측 (image prediction)**\
이미지 한 장에 대한 모델의 전체 추론 결과다.
사람을 한 명도 찾지 못하면 검출 결과가 0개다.

**신뢰도 (score)**\
모델이 개별 검출 결과에 매긴 점수다.
같은 점수라도 모델에 따라 실제 정밀도는 다를 수 있다.

**상자 겹침 비율 (IoU)**\
두 상자가 겹친 넓이를 합집합 넓이로 나눈 값이다.
완전히 겹치면 1, 겹치지 않으면 0이다.
예를 들어 두 상자가 각각 75 px²이고 50 px²가 겹친다.
합집합은 75 + 75 − 50 = 100 px²다.
이때 IoU는 50 ÷ 100 = 0.50이다.

**중복 억제 (NMS)**\
예측 상자끼리 많이 겹치면 점수가 낮은 상자를 걸러 내는 방식이다.
정답 상자와의 짝짓기에는 별도의 IoU 기준을 쓴다.

**짝짓기 (matching)**\
한 이미지 안에서 예측 상자와 정답 상자를 1대1로 연결하는 일이다.
고정 기준 평가에서는 신뢰도가 높은 예측부터 짝을 찾는다.

**정검출 (TP)**\
신뢰도 기준을 통과하고 정답 상자와 짝이 된 예측이다.

**오검출 (오탐, FP)**\
신뢰도 기준을 통과했지만 정답 상자와 짝이 없는 예측이다.
정답 상자가 누락되면 실제 사람을 찾아도 오검출로 센다.

**미검출 (미탐, FN)**\
짝이 되는 예측이 없는 정답 상자다.

**중복 검출**\
같은 사람을 여러 상자로 예측한 경우다.
예를 들어 정답이 한 개이고 예측 두 개가 모두 기준을 넘었다.
신뢰도가 높은 예측을 먼저 정답과 짝짓는다.
남은 예측은 오검출 한 개로 센다.

[추론 결과](specs/evaluation/eval-inference-architecture.md#52-추론-결과-predictionsjson) · [고정 평가 조건](specs/evaluation/evaluation-protocol.md#5-고정-평가-조건) · [짝짓기](specs/evaluation/evaluation-protocol.md#61-짝짓기)

## 평가 방법

**정량적 평가 (정량 평가, Quantitative Evaluation)**\
정답 상자와 예측 상자를 비교해 검출 성능을 수치로 나타낸다.
같은 데이터와 조건에서 파인튜닝 전후의 AP와 재현율 등을 비교한다.
메타데이터로 장면을 나눠 환경별 성능도 측정한다.
각 환경의 이미지 수와 정답 상자 수도 함께 확인한다.

**정성적 평가 (정성 평가, Qualitative Evaluation)**\
사람이 실제 이미지에서 정답 상자와 예측 상자를 검토한다.
확인할 문제를 정하고 그에 맞는 사례를 고른다.
사례 선별과 상자 표시는 자동화할 수 있다.
같은 장면에서 파인튜닝 전후의 검출 결과를 비교한다.
반복되는 오류에서 원인 가설을 세우고 후속 실험으로 검증한다.

예를 들어 군중 장면의 재현율을 전체 재현율과 비교하는 일은 정량 평가다.
군중 장면에서 놓친 보행자가 다른 사람에게 가려졌는지 살피는 일은 정성 평가다.

[정량 평가 방법](specs/evaluation/quantitative-evaluation.md) · [정성 평가 방법](specs/evaluation/qualitative-evaluation.md) · [평가 요구사항](plans/phase_2/evaluation/evaluation-spec.md#24-정량-평가-task-04-task-02) · [개선 실험](plans/phase_2/evaluation/error-analysis-strategy.md#2-개선-전략-및-실험-설계)

## 평가 지표

**정밀도 (precision)**\
평가한 예측 중 정검출의 비율이다.
분모는 정검출과 오검출의 합이다.

**재현율 (recall)**\
전체 정답 상자 중 모델이 찾은 비율이다.
분모는 정검출과 미검출의 합이다.

**F1 점수**\
정밀도와 재현율의 조화 평균이다.

예를 들어 정답 10개와 예측 9개 중 8쌍이 일치했다고 하자.
정검출(TP)은 8개, 오검출(FP)은 1개다.
미검출(FN)은 2개다.

| 질문 | 계산 | 결과 |
|---|---|---:|
| 예측 9개 중 몇 개가 맞았나? | 정밀도 = 8 ÷ 9 | 88.9% |
| 정답 10개 중 몇 개를 찾았나? | 재현율 = 8 ÷ 10 | 80.0% |
| 두 비율을 함께 보면 어떤가? | F1 = 2 × 8 ÷ (2 × 8 + 1 + 2) | 84.2% |

평가 결과는 이 비율을 0~1로 기록한다.
예를 들어 재현율 80%는 `0.8`이다.

> [!note] [평가 코드](../../src/eval/metrics.py)의 `null` 해석
> 정답이 있어도 예측이 없으면 재현율은 0이다.
> 이때 정밀도와 F1은 계산할 수 없어 `null`이다.
> 정답이 없으면 재현율이 `null`이다.
> 정밀도와 재현율이 모두 0이어도 F1은 `null`이다.
> 조화 평균의 분모가 두 값의 합이기 때문이다.

**공통 고정 기준**\
모든 모델의 정밀도와 재현율을 비교할 때 쓰는 기준이다.
신뢰도는 0.25 이상, 짝짓기 IoU는 0.50 이상이다.

**모델별 신뢰도 기준값 (평가 `best_conf`)**\
검증 분할에서 시험한 값 중 F1이 가장 높은 신뢰도 기준값이다.
동점이면 낮은 값을 고르고 최종 평가에도 그대로 쓴다.

**검출 영역 정확도 (detection area accuracy)**\
[KISA IoU 방식](plans/phase_2/evaluation/evaluation-spec.md#kisa-인증-기준과-프로젝트-적용-범위)에서 이벤트 시작 프레임의 정답 상자와 예측 상자가 겹치는 정도다.
[상자 겹침 비율](#추론과-짝짓기)로 측정한다.

**프레임 검출률 (frame detection rate)**\
이벤트 구간에서 평가 대상 프레임 중 올바르게 검출한 비율이다.
미검출 프레임의 포함 여부는 시험 지침을 따른다.
FPS는 초당 처리한 프레임 수를 뜻한다.

**평균 정밀도 (AP)**\
신뢰도 순으로 예측을 늘리며 그린 정밀도·재현율 곡선 아래의 넓이다.
AP50과 AP75는 각각 IoU 0.50과 0.75를 기준으로 한다.

**AP50-95**\
IoU 기준 10개에서 구한 AP의 평균이다.
기준은 0.50부터 0.95까지 0.05 간격이다.

**클래스별 AP의 평균 (mAP)**\
모든 클래스의 AP를 같은 비중으로 평균한 값이다.
`person` 한 클래스만 평가하므로 같은 조건에서 mAP와 AP는 같다.

**이미지당 오검출 수 (false positives per image, FPPI)**\
고정한 신뢰도 기준에서 오검출 상자 수를 전체 평가 이미지 수로 나눈 값이다.
한 이미지에 오검출이 여러 개면 모두 센다.
FPPI는 1을 넘을 수 있다.

**로그 평균 미검출률 (log-average miss rate, LAMR)**\
신뢰도 기준을 바꾸며 FPPI와 미검출률(1 − 재현율)을 구한다.
정해진 여러 FPPI 지점에서 미검출률의 기하평균을 낸다.
값이 낮을수록 좋다.
[Dollár 등의 보행자 검출 평가](https://www.cvlibs.net/projects/autonomous_vision_survey/literature/Dollar2011PAMI.pdf#page=7)는
FPPI 0.01부터 1까지 로그 간격이 같은 9개 지점을 쓴다.

**평균 재현율 (AR100)**\
이미지당 상위 예측 100개까지 고려한 재현율의 평균이다.
IoU 0.50부터 0.95까지 0.05 간격으로 평균한다.

**LibreYOLO 학습 지표의 별칭**\
학습 기록의 `metrics/precision`은 mAP50-95를 가리킨다.
`metrics/recall`은 AR100을 가리킨다.\
_피할 표현_ 고정 기준 정밀도·재현율

[평가 지표](specs/evaluation/evaluation-protocol.md#1-지표-이름) · [평가 기준값](specs/evaluation/evaluation-protocol.md#62-기준값) · [학습 지표와 별칭](records/libreyolo/libreyolo-metrics.md#3-검증-정확도-coco-지표) · [학습 중 신뢰도 기준값](records/libreyolo/libreyolo-metrics.md#4-신뢰도-기준값)

## 최종 솔루션의 알람 평가

**신호 주기 (signal cycle)**\
신호가 같은 단계로 돌아올 때까지의 한 주기다.
신호 연동 시험에서는 한 주기를 한 사례로 셀 수 있다.

**시험 시나리오 (test scenario)**\
장면, 신호 상태, 평가 구간과 기대 출력을 정한 시험 사례다.

**정상 사례 (음성 사례, negative sample)**\
경고가 필요 없는 신호 주기 또는 시험 시나리오다.
인도에서 대기하는 사람이 있어도 경고 조건에 들지 않으면 정상이다.

**오탐 유발 사례 (hard negative)**\
경고가 필요한 상황과 혼동하기 쉬운 정상 사례다.
사람처럼 보이는 구조물이나 야간 전조등이 그 예다.

**혼동행렬 (confusion matrix)**\
실제 경고 필요 여부와 시스템의 알람 출력을 대조한 표다.
아래 표에서는 사례마다 알람 발생 여부를 한 번 판정한다.

| 실제 상태 | 알람 발생 | 알람 미발생 |
|---|---|---|
| 경고 필요 | 정탐 (TP) | 미탐 (FN) |
| 경고 불필요 | 오탐 (FP) | 진음성 (TN) |

**진음성 (true negative, TN)**\
정상 사례에서 알람이 한 번도 발생하지 않은 경우다.
객체 검출에서는 배경을 몇 건으로 셀지 정해져 있지 않다.
검출 혼동행렬의 배경 칸으로 TN을 구할 수 없다.

**특이도 (specificity, 진음성률, true negative rate, TNR)**\
정상 사례 중 알람이 없었던 비율이다.
`TN / (TN + FP)`로 계산한다.
정상 사례가 없으면 계산할 수 없다.

**오탐률 (false positive rate, FPR)**\
정상 사례 중 알람이 한 번 이상 발생한 비율이다.
`FP / (TN + FP) = 1 − 특이도`다.
정밀도는 알람이 발생한 사례 중 경고가 필요했던 비율이다.
따라서 `1 − 정밀도`의 분모는 알람이 발생한 사례 수다.

**미탐률 (false negative rate, FNR)**\
경고가 필요한 사례 중 알람이 없었던 비율이다.
`FN / (TP + FN) = 1 − 재현율`이다.

**시간당 오경보 횟수 (false alarms per hour)**\
실제 오경보 출력 횟수를 관측 시간(h)으로 나눈 값이다.
예를 들어 한 시간 동안 정상 주기 하나에서만 알람이 세 번 울렸다.
특이도 계산에는 FP 한 건, 시간당 오경보에는 세 건을 센다.

[최종 솔루션 특이도 평가와 판정 예시](plans/phase_2/evaluation/evaluation-spec.md#32-최종-솔루션-특이도-평가-perf-004)

## 조건별 평가와 오류 분석

**슬라이스 (slice)**\
한 분할 안에서 같은 조건으로 묶은 이미지 집합이다.
검증 분할에서 비가 오는 장면만 모으면 하나의 슬라이스다.

**메타데이터 (metadata)**\
이미지 또는 정답 상자의 특성을 설명하는 정보다.
날씨는 이미지에, 상자 크기는 개별 정답에 속한다.
같은 분할에서 `file_name`으로 이미지 메타데이터와 평가 결과를 연결한다.
모델을 바꿔도 같은 메타데이터로 성능을 집계하고 검토할 장면을 고른다.

**항목 없음 (`missing`)**\
해당 출처에서 항목 자체를 제공하지 않는 상태다.
AI Hub 110의 날씨가 여기에 해당한다.

**값 미상 (`unknown`)**\
항목은 있지만 값이 비었거나 읽을 수 없는 상태다.
AI Hub 101에서 날씨 값이 비어 있으면 여기에 해당한다.

**군중 이미지 (`crowd`)**\
사람 정답 상자가 10개 이상인 이미지다.
한 상자가 여러 사람을 가리킨다는 뜻은 아니다.

**소형 보행자 (`small`)**\
평가 이미지에서 정답 상자 넓이가 1,024 px² 미만인 사람이다.
같은 사람도 해상도를 줄이면 크기 구간이 바뀔 수 있다.

**라벨 누락**\
이미지에 보이는 사람의 정답 상자가 빠진 경우다.
모델이 놓친 사람을 세는 미검출과 구분한다.

**분할 간 중복**\
서로 다른 분할에 내용이 같은 이미지가 있는 경우다.
파일명이 달라도 이미지 내용이 같을 수 있다.

[메타데이터 구분](specs/data/metadata-schema.md#1-원칙) · [군중 기준](specs/data/metadata-schema.md#31-density-경계) · [크기 기준](specs/evaluation/evaluation-protocol.md#5-고정-평가-조건) · [오류 사례](plans/phase_2/evaluation/error-analysis-strategy.md#12-정성정량-교차-관찰)
