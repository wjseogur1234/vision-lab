---
type: plan
version: "0.0.0-draft.9"
status: 진행
tags: [requirements, evaluation, inference, metadata, api]
phase: [2]
sources: ["wiki/plans/phase_2/roadmap/phase2-plan.md", "wiki/plans/phase_1/baseline/baseline-spec.md", "wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/specs/evaluation/evaluation-protocol.md", "wiki/GLOSSARY.md"]
created: 2026-12-11
updated: 2026-12-21
---

# 추론·평가 요구사항

Phase 2의 목표는 같은 검증 이미지에서 모델별 검출 결과를 비교하는 것이다.
구현을 검토할 때는 [기능 요구사항](#2-기능-요구사항)의 ID와 결과 파일을 대조한다.
마지막으로 [완료 조건](#4-완료-조건)을 확인한다.
용어는 [용어집](../../../GLOSSARY.md)을 따른다.

| 문서 | 다루는 것 |
|---|---|
| 이 페이지 | 추론·평가 시스템의 기능·비기능 요구사항 |
| [baseline-spec](../../phase_1/baseline/baseline-spec.md) | 기준 모델, 학습 조건, 합격 기준 초안과 Orin Nano 30 fps 목표 |
| [evaluation-protocol](../../../specs/evaluation/evaluation-protocol.md) | 비교 조건의 값, 지표 정의, 모델 역할 |
| [eval-inference-architecture](../../../specs/evaluation/eval-inference-architecture.md) | 모듈, 파일 형식 |
| [mlflow-tracking-spec](../../../specs/tracking/mlflow-tracking-spec.md) | MLflow 이름, tag, 기록 항목 |

## 1. 범위

- 기본 평가 데이터는 `detect-person-all-640-2split-v2`의 val이다.
- 110 전용 검증은 `detect-person-110-100k-640-2split-v2`의 val로 분리한다.
- 두 데이터셋은 [버전과 평가 범위](../../../records/experiments/baseline-evaluation-report.md#2분할-v2-검증-결과)가 다르다.
- [평가 대상](../../../specs/evaluation/evaluation-protocol.md#3-평가-대상)은 모델 구조 5개와 가중치 9개다.
  COCO 사전 학습 4개와 학습 가중치 5개를 쓴다.
  P2는 학습한 YOLO9-S와 비교한다.
- 새 학습, 재라벨링, 배포, Orin Nano 최적화는 범위 밖이다.

## 2. 기능 요구사항

### 2.1 데이터 품질 검증 (TASK-01)

| ID | 요구사항 |
|---|---|
| DV-1 | COCO의 모든 이미지 파일이 있고 열리는지 확인한다 |
| DV-2 | 상자가 이미지 안에 있고 `w`, `h`가 0보다 큰지 확인한다 |
| DV-3 | `category_id`가 `categories`에 있는지 확인한다 |
| DV-4 | `manifest.csv`와 COCO 이미지가 1대1로 맞는지 확인한다 |
| DV-5 | 분할별 양성·배경 이미지 수, 이미지당 객체 수, 상자 크기 분포를 센다 |
| DV-6 | 같은 파일·장소·촬영 묶음이 두 분할에 있는지 확인한다 |
| DV-7 | 같은 내용의 이미지가 다른 이름으로 있는지 확인한다 |
| DV-8 | 검사 결과와 분포를 파일로 저장한다. 표본의 GT는 검수 도구로 확인한다 |
| DV-9 | 데이터셋 파일을 바꾸지 않는다 |

### 2.2 메타데이터 (TASK-05)

| ID | 요구사항 |
|---|---|
| MD-1 | 이미지 단위 표와 객체 단위 표를 따로 만든다 |
| MD-2 | 값마다 출처(`source`, `derived`, `inferred`)를 정한다 |
| MD-3 | 없는 값은 `missing`과 `unknown`으로 나눈다. 값을 지어내지 않는다 |
| MD-4 | 모델 추론 결과와 따로 저장한다. 모델을 바꿔도 다시 쓴다 |
| MD-5 | 입력 파일 해시를 기록한다. 입력이 바뀌면 평가 도구가 알아챈다 |
| MD-6 | 저장 전에 행 수와 값 목록을 검사한다 |

스키마: [metadata-schema](../../../specs/data/metadata-schema.md)

### 2.3 추론 (TASK-03)

| ID | 요구사항 |
|---|---|
| IN-1 | 레지스트리의 모델 ID로 모델을 고른다. 추론 코드를 고치지 않고 모델을 바꾼다 |
| IN-2 | 이미지 1장과 이미지 목록(배치)을 추론한다 |
| IN-3 | 이미지별 예측에 이미지 ID, 모델 ID와 지연 시간을 담는다. 검출 결과마다 범주 ID, 상자와 신뢰도를 기록한다 |
| IN-4 | 상자는 COCO `[x, y, w, h]`, 추론한 이미지의 px 좌표로 쓴다 |
| IN-5 | `person`의 클래스 번호 0을 가공 COCO의 `category_id=1`에 대응시킨다. 다른 클래스는 제외한다 |
| IN-6 | 이미지별 예측을 파일에 쓴다. 검출 결과가 0개인 이미지도 포함한다 |
| IN-7 | 검수 도구에서 이미지 위에 예측 상자를 표시할 수 있도록 좌표를 저장한다 |
| IN-8 | 가중치 해시가 레지스트리와 다르면 멈춘다 |
| IN-9 | `infer` 패키지는 학습, 평가, API 코드를 import하지 않는다 |

### 2.4 정량 평가 (TASK-04, TASK-02)

| ID | 요구사항 |
|---|---|
| EV-1 | COCO AP(`AP50-95`, `AP50`, `AP75`, 크기별 AP, AR)를 계산한다 |
| EV-2 | 공통 고정 기준으로 정검출(TP), 오검출(FP), 미검출(FN), 정밀도, 재현율, F1을 계산한다 |
| EV-3 | 신뢰도 스윕과 IoU 스윕을 계산한다. PR 곡선과 F1-신뢰도 곡선을 저장한다 |
| EV-4 | 모델별 `best_conf`를 val에서 고른다. 공통 기준 지표와 따로 적는다 |
| EV-5 | 이미지별 결과와 짝짓기 결과를 저장한다 |
| EV-6 | 배경 이미지의 오검출을 센다 |
| EV-7 | 크기별 recall을 계산한다 |
| EV-8 | 두 평가 Run의 조건이 다르면 비교하지 않는다 |
| EV-9 | 구조가 같은 학습 가중치와 기준 가중치의 지표 차이(Δ)를 계산한다 |
| EV-10 | recall과 FN을 AP와 함께 보고한다 |
| EV-11 | v2 점수는 검증 결과로 보고한다. 기존 val·test의 AP를 평균하지 않는다 |

**EV-2·EV-5·EV-6 확인 예시**

[평가 결과 폴더](../../../specs/evaluation/eval-inference-architecture.md#53-평가-실행-폴더)에서 같은 실행의 두 파일을 연다.

| `per_image.csv`에서 계산할 값 | `metrics.json`에서 대조할 값 |
|---|---|
| 전체 행의 `tp`, `fp`, `fn` 합계 | `fixed.tp`, `fixed.fp`, `fixed.fn` |
| `gt=0`이면서 `fp>0`인 행 수 | `negatives.fp_images` |
| `gt=0`인 행의 `fp` 합계 | `negatives.fp` |

배경 이미지 한 장에 오검출이 3개면 이미지 수는 1장, 상자 수는 3개 늘어난다.
[고정 기준값](../../../specs/evaluation/evaluation-protocol.md#6-고정-기준값-지표)으로 계산한 값끼리 대조한다.

### 2.5 슬라이스 평가 (TASK-06)

| ID | 요구사항 |
|---|---|
| SL-1 | 메타데이터 값마다 이미지 수, GT 수, P, R, F1, AP, FP, FN을 계산한다 |
| SL-2 | 두 값을 묶은 복합 조건도 계산한다 |
| SL-3 | 표본이 적은 슬라이스를 표시한다 |
| SL-4 | `missing`·`unknown` 값을 다른 값과 섞지 않는다 |
| SL-5 | 기준 가중치 대비 변화를 계산한다 |
| SL-6 | 전체 지표를 먼저 계산한 뒤 슬라이스를 계산한다 |

### 2.6 정성 평가 (TASK-07)

| ID | 요구사항 |
|---|---|
| QL-1 | GT와 예측 상자를 한 이미지에 다른 색으로 그린다 |
| QL-2 | FN·FP가 많은 이미지, 배경 이미지 오검출, 낮은 IoU TP, 낮은 신뢰도 TP, 정상 TP 표본을 자동으로 고른다 |
| QL-3 | 같은 이미지의 두 모델 결과를 대조한다. 비교 실행의 순위로 검토 대상을 고른다 |
| QL-4 | 메타데이터 값으로 사례를 고를 수 있다 |
| QL-5 | 실패 원인은 사람이 검토해 적는다. 코드가 정하지 않는다 |

### 2.7 실험 기록 (TASK-08)

| ID | 요구사항 |
|---|---|
| TR-1 | 평가 Run을 MLflow에 기록한다. 실험 목적, 가설, 변경 사항을 Description에 쓴다 |
| TR-2 | 모델, 가중치, checkpoint, 데이터 버전, 평가 설정, git 커밋, 실행 환경을 기록한다 |
| TR-3 | 평가 Run과 학습 Run을 tag로 잇는다 |
| TR-4 | 실패한 Run을 지우지 않는다. 비교에서 뺄 수 있게 표시한다 |
| TR-5 | 기존 Run 기록을 바꾸거나 지우지 않는다 |

규칙: [mlflow-tracking-spec 7절](../../../specs/tracking/mlflow-tracking-spec.md#7-평가-run)

### 2.8 추론 API (TASK-09)

| ID | 요구사항 |
|---|---|
| API-1 | 요청·응답 형식, 모델 선택, 입력 검증, 오류 형식을 정의한다 |
| API-2 | 추론 엔진은 API framework를 import하지 않는다 |
| API-3 | 응답의 상자 형식은 추론 결과 파일과 같다 |
| API-4 | 이번 Phase는 설계만 한다. 서버를 배포하지 않는다 |

설계: [inference-api-spec](../inference/inference-api-spec.md)

## 3. 비기능 요구사항

| ID | 구분 | 요구사항 |
|---|---|---|
| NF-1 | 재현성 | 같은 가중치, 데이터, 설정, 코드, 장비면 같은 지표가 나온다. AP 차이는 0.0005 이하다(제안 값. GPU 연산 순서 차이를 허용한다) |
| NF-2 | 추적성 | 모든 결과 파일에서 모델 ID, 가중치 해시, 데이터 해시, git 커밋을 찾을 수 있다 |
| NF-3 | 설정 기반 실행 | 모델, 분할, 기준값은 설정으로 바꾼다. 코드를 고치지 않는다 |
| NF-4 | 분리 | 추론, 평가, 메타데이터, 기록, API의 책임을 나눈다. 의존 방향을 지킨다 |
| NF-5 | 시험 가능성 | 지표 계산은 GPU와 실제 데이터 없이 단위 테스트를 돌린다 |
| NF-6 | 비파괴 | 원본 데이터, 가공 데이터셋, 기존 checkpoint, 기존 MLflow Run을 바꾸지 않는다 |
| NF-7 | 의존성 | `lab` 이미지에 없는 라이브러리를 들이지 않는다. 필요하면 사용자에게 먼저 묻는다 |
| NF-8 | 실행 환경 | 전처리·학습·추론·평가는 `lab`에서 한다. 검수 앱은 `fiftyone` 서비스를 쓴다 |
| NF-9 | 정직한 보고 | 실행하지 않은 평가를 완료로 보고하지 않는다. 확인하지 않은 값은 가정으로 적는다 |

## 4. 완료 조건

[phase2-plan 4절](../roadmap/phase2-plan.md#4-작업-분해와-완료-조건)의 TASK별 완료 조건을 모두 만족한다.
추가로 다음을 만족한다.

- 가중치 9개 각각에 `experiment.status=valid`인 검증 실행이 있다.
- 같은 v2 입력으로 반복 평가한 결과를 대조한다.
- 이미지별 TP·FP·FN의 합이 전체 지표와 맞는다.
- 기존 학습 점수와의 회귀 확인은 당시 분할과 가중치로 한정한다. [evaluation-protocol 10.1절](../../../specs/evaluation/evaluation-protocol.md#101-회귀-확인)
- 비교 실행으로 같은 구조 4쌍과 P2 구조 1쌍을 검증한다.
- 코드와 설계 문서의 파일 형식이 같다.

> [!note] 갱신됨 (2026-12-20)
> [코드 검토 기록](../../../records/experiments/evaluation-code-review.md)과 실제 모델 재평가를 구분한다.
> 현재 v2에서는 데이터 검사까지 마쳤다. 위 완료 조건은 아직 충족하지 않았다.
