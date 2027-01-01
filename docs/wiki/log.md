---
type: overview
version: "0.31.0"
tags: [wiki, log]
sources: ["wiki/records/datasets/validation-overview.md", "wiki/specs/evaluation/qualitative-evaluation.md", "wiki/specs/adr/adr-0015-fiftyone-saved-views.md", "wiki/specs/adr/adr-0014-task-first-experiments.md", "wiki/specs/tracking/experiment-classification-log-design.md", "../README.md", "wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/specs/tracking/ssot-spec.md", "wiki/AGENTS.md", "wiki/GLOSSARY.md"]
created: 2026-11-16
updated: 2027-01-01
---

# Log

최근 변경부터 기록한다.
현재 절차는 [목차](index.md)에서 찾는다.
이전 실행의 경로와 이름은 해당 날짜의 기록을 따른다.
[기록 형식](AGENTS.md#indexmd--logmd)

## [2027-01-01] lint | 게시 원본 보존과 검수 모드 전환

- [목차](index.md)와 [실험 디렉토리](specs/tracking/experiment-classification-log-design.md#디스크에서-원본과-링크-찾기)에 [검토용 표](specs/evaluation/qualitative-evaluation.md#검토용-표-만들기)를 연결했다.
- [수동 모드 전환](../../README.md#기존-검증본을-수동-모드로-열기)과 초기 등록을 나눴다. [동기화 시점](specs/evaluation/eval-inference-architecture.md#56-비교-폴더)은 게시 완료 기준으로 명시했다.
- [가공본별 샘플 식별](specs/data/dataset-identity.md#가공본별-샘플-식별)에 기존 형식과 프레임 목록을 구분했다.
- [색인 복원](specs/tracking/ssot-spec.md#4-색인과-보고서-재생성)과 [그룹 이름 이관](specs/tracking/mlflow-tracking-spec.md#기존-그룹-이름-이관-2026-12-29)에 서버 준비 단계를 추가했다.

## [2027-01-01] lint | 데이터셋과 MLflow 실행, FiftyOne 검수 연결

- [목차](index.md)와 [개요](overview.md#데이터셋에서-검수-화면까지)에 가공본부터 검수까지의 흐름을 연결했다.
- [검수 모드](../../README.md#fiftyone에서-가공-데이터셋-살펴보기)별 볼륨과 [val 복구 순서](specs/tracking/ssot-spec.md#val-검수-복구-순서)를 구분했다.
- [등록 규격](specs/data/dataset-identity.md)에 분할 중복과 검증본 재사용 기준을 반영했다.
- [정성 평가](specs/evaluation/qualitative-evaluation.md#fiftyone-저장-뷰), [연결 상태](specs/tracking/mlflow-tracking-spec.md#fiftyone-연결-상태), [실험 흐름도](specs/tracking/experiment-classification-log-design.md#평가-두-건에서-검수-화면까지)에 신규·과거 실행의 처리 조건을 맞췄다.
- [이관 기록](records/datasets/dataset-migration-results.md#로컬-증거와-롤백)과 [재평가 전 기록](records/experiments/baseline-evaluation-report.md#평가와-검수-기록)에 이전 경로와 현재 확인 방법을 구분했다.

## [2026-12-31] query | 검증 데이터의 환경별 표본 분포

- [검증 데이터 현황](records/datasets/validation-overview.md)에 학습 데이터 제외 근거와 80개 조건의 표본 수를 기록했다.

## [2026-12-31] schema | 새 val 실행 자동 연결과 과거 실행 선택

- [검수 앱](../../README.md#val-평가와-비교-자동-연결)은 기존 검증본을 재사용한다. 새 평가는 검증 분할만 등록한다.
- [MLflow 상태](specs/tracking/mlflow-tracking-spec.md#fiftyone-연결-상태)에 이전 평가 32건과 비교 22건을 선택 대기로 표시했다.
- [비교 뷰](specs/evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)는 연결된 평가의 예측만 표시한다.
- [카탈로그](specs/data/dataset-identity.md#64-실행-인덱스와-검수-등록)는 등록된 검증본과 저장 뷰를 표시한다.

## [2026-12-31] schema | 루트 환경 설정 통합과 검증본 카탈로그

- [환경 구성](../../README.md#환경-구성)에서 Docker 경로와 검수 설정, 앱 주소를 루트 `.env` 하나로 통합했다.
- 작업 YAML 5개는 `MLFLOW_TRACKING_URI`를 읽는다. [환경 예시](../../.env.example)에는 주석과 빈 변수만 둔다.
- Compose 파일을 [docker](../../docker/)에 모았다. 프로젝트 루트에서 `docker compose`를 실행한다.
- [카탈로그](specs/data/dataset-identity.md#64-실행-인덱스와-검수-등록)에 원천별 계보와 이미지 공유 경로를 표시했다.
- [수동 검수](../../README.md#검증본만-수동으로-연결)는 두 평가 실험의 이름과 맞추고 검증 이미지와 정답, 메타데이터만 연결한다.

## [2026-12-31] schema | FiftyOne 모델별 라벨과 오류 필터

- [모델 그룹](specs/evaluation/qualitative-evaluation.md#모델별-라벨과-오류-필터)에 예측과 미검출, 이미지별 판정 수를 묶었다.
- 환경과 장면, 상자 속성으로 사례를 좁히는 절차를 추가했다.

## [2026-12-30] schema | 공유 이미지 링크 단축

- 파생본 7개의 이미지 링크와 프레임 입력 2개를 실제 폴더에 직접 연결했다.
- [링크 복원 절차](specs/data/dvc-tracking.md#복구-순서)에 기존 대상 대조를 추가했다.

## [2026-12-30] schema | 가공본 경로 전환과 데이터셋 카탈로그 생성

- [데이터셋 경로](../../README.md#가공-데이터-경로)를 `raw/`, `smoke/`, `catalog/`로 나눴다.
- [카탈로그](specs/data/dataset-identity.md#64-실행-인덱스와-검수-등록)에 계보와 관련 실행을 연결했다.
- [MLflow](specs/tracking/mlflow-tracking-spec.md)와 [검수 앱](specs/evaluation/qualitative-evaluation.md)의 가공 경로를 옮겼다.
- 경로 전환 백업을 외장 `backup/`에 보관하고 [복원 절차](specs/data/dvc-tracking.md#복구-순서)를 갱신했다.

## [2026-12-30] schema | MLflow 평가와 비교를 FiftyOne에 자동 연결

- [검수 앱](specs/evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)이 실행 중에 새 결과를 가져온다.
- 혼합과 110 등 검증된 릴리스별로 지표와 정성 사례를 연결한다.
- [실행 조회](specs/tracking/experiment-classification-log-design.md#7-outputs와-mlflow-fiftyone에서-실행-찾기)와 [MLflow 규격](specs/tracking/mlflow-tracking-spec.md)을 갱신했다.

## [2026-12-30] schema | 현행 데이터 복원 경로 분리

- 등록본 13개의 검증 근거를 `data/registry/validation.csv`로 옮겼다.
- [복원 검증](specs/data/dvc-tracking.md#복구-순서)은 주 DVC 캐시와 외부 원본, 보조 자료를 사용한다.
- 이전 이관용 `outputs/inventory/`는 현행 복원에 사용하지 않는다.

## [2026-12-30] schema | 가공본 7개와 학습 설정 6개 DVC 등록

- [DVC 복구 순서](specs/data/dvc-tracking.md#복구-순서)에 현행 등록본 13개와 공유 링크 복원을 반영했다.
- 가공본 포인터 15개와 학습 설정 포인터 17개를 별도 공간에 복원했다.
- 기존 UID와 분할 지문을 유지했다.

## [2026-12-29] schema | FiftyOne 검수 뷰와 MLflow 바로가기

- [ADR-0015](specs/adr/adr-0015-fiftyone-saved-views.md)에 모델과 체크포인트 표시 기준을 기록했다.
- [110 검증셋](specs/evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)의 평가 뷰 64개와 비교 뷰 22개를 이관했다. 데이터 검수 등 나머지 뷰 14개는 유지했다.
- [Run 설명](specs/tracking/mlflow-tracking-spec.md#실행-로그와-연관-실행) 27건과 [색인](specs/tracking/ssot-spec.md#1-같은-실행인지-확인한다)을 갱신했다. [RF-DETR-S](specs/tracking/experiment-classification-log-design.md#rf-detr-s-50에폭과-100에폭-비교) 링크 6개를 브라우저에서 확인했다.

## [2026-12-29] schema | 실험 조회 경로와 기록 당시 이름 구분

- [개요](overview.md#52-결과와-기록)와 [용어집](GLOSSARY.md#학습과-실험-기록)에 작업 폴더, Run Name과 저장 뷰의 관계를 정리했다.
- [색인](specs/tracking/ssot-spec.md#1-같은-실행인지-확인한다)에서 서버의 실험명과 원본 기록의 실험명을 구분했다.
- [RF-DETR-S 50·100에폭 비교](specs/tracking/experiment-classification-log-design.md#rf-detr-s-50에폭과-100에폭-비교)를 [FiftyOne 저장 뷰](specs/evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)와 연결했다.
- [기존 학습 조회](plans/phase_1/tracking/training-naming-plan.md#실제-실행-기록-확인), [검증 결과](records/experiments/detection-v2-results.md)와 [평가·비교 표](records/experiments/baseline-evaluation-report.md#비교-실행의-입력)의 링크를 갱신했다.

## [2026-12-29] schema | 작업별 MLflow 실험명

- [ADR-0014](specs/adr/adr-0014-task-first-experiments.md)에 작업과 데이터셋 약칭 규칙을 기록했다.
- [실험 그룹 5개](specs/tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)의 이름을 변경했다. 실험 ID와 Run 59건의 ID를 유지했다.
- [실행 색인](../../outputs/workspace/detect/experiments.csv)에서 현재 이름과 기록 당시의 이름을 구분했다.

## [2026-12-29] schema | 실행 폴더와 웹 화면 대조

- [실행별 위치](../../README.md#실행-폴더와-로그)에 로컬 기록, MLflow 링크와 검수 검색어를 연결했다.
- [실행 색인](specs/tracking/ssot-spec.md#1-같은-실행인지-확인한다)에 ID 대조와 검색어 표시 조건을 적었다.
- [MLflow 실행 이름](specs/tracking/mlflow-tracking-spec.md#4-run-이름-규칙)에 이전 경로 태그의 갱신 범위를 적었다.

## [2026-12-29] schema | 실험 저장 구조와 조회 흐름

- [프로젝트 구조](../../README.md#실험-흐름과-디렉토리-구조)에 실행 흐름도와 주요 디렉토리를 추가했다.
- [실험 기록 구조](specs/tracking/experiment-classification-log-design.md#7-outputs와-mlflow-fiftyone에서-실행-찾기)에 게시와 복원, 원본과 링크, 평가 비교와 검수 흐름을 그렸다.

## [2026-12-29] schema | MLflow 원본과 FiftyOne 연결

- [기준 원본](specs/tracking/ssot-spec.md)에 작업 링크 복원과 가중치 보존 조건을 적었다.
- [검수 화면](specs/evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)에 MLflow 조회 절차를 반영했다.
- [이관 절차](../../README.md#실험-파일-저장과-복원)와 학습·평가·DVC 경로를 갱신했다.

## [2026-12-28] schema | MLflow에서 실행 로그와 연관 실행 조회

- [MLflow 기록 규격](specs/tracking/mlflow-tracking-spec.md#실행-로그와-연관-실행)에 기본 업로드와 기존 Run 동기화 절차를 추가했다.
- [단독 추론](specs/evaluation/eval-inference-architecture.md#4-데이터-흐름)과 [실행 분류](specs/tracking/experiment-classification-log-design.md#71-로그-계층-구조)의 기록 범위를 갱신했다.
- [기준 원본](specs/tracking/ssot-spec.md#mlflow-실행-링크-복원)에 링크 복원 범위를 명시했다.

## [2026-12-28] schema | 실험 로그의 기준 원본과 복원 범위

- 생성: [ssot-spec](specs/tracking/ssot-spec.md)
- 갱신: [목차](index.md#실험-기록)
- 실행 상태, 입력 검증과 지표 집계를 구분했다. 색인으로 다시 만드는 파일과 별도 보존할 기록을 정리했다.

## [2026-12-24] schema | MLflow Run Name에 실행 폴더명 전체 표시

- [실행명](specs/tracking/mlflow-tracking-spec.md#4-run-이름-규칙)의 날짜를 마이크로초까지 확장했다. 같은 날 같은 모델을 평가한 실행도 폴더명으로 구분한다.

## [2026-12-24] schema | MLflow 실험 분류와 데이터셋 경로 및 Run Name 전환

- [실험 목록](specs/tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)에서 작업 종류를 `kind`로 구분한다.
- [Run Name](specs/tracking/mlflow-tracking-spec.md#4-run-이름-규칙)에 날짜와 모델 키를 표시한다. 비교는 A, B 순서다.
- [식별 지침](specs/data/dataset-identity.md)에 이전 입력 경로 보존 방식을 기록했다.

## [2026-12-24] schema | FiftyOne 등록 이름과 이미지 경로 통일

- [식별 지침](specs/data/dataset-identity.md)에 실제 폴더 이름과 이전 등록 이름의 대응을 기록했다.
- [검수 화면](specs/evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)에서 101의 두 검수 이력을 구분한다.

## [2026-12-24] schema | 위키 발행 버전과 내용 대조

- 첫 발행 문서는 `0.1.0`으로 올렸다. 기존 발행 예정 판본은 초안 접미사를 뺐다.
- [목차](index.md)와 [프로젝트 개요](overview.md)에서 진행 상태와 발행 버전을 구분했다.
- [식별 지침](specs/data/dataset-identity.md) 1.3.0, [전환 계획](plans/phase_2/data/dataset-migration-plan.md) 1.2.0과 [실행 지시문](plans/phase_2/data/codex-dataset-migration.md)을 연결했다.
- [Phase 2 계획](plans/phase_2/roadmap/phase2-plan.md)과 [기준선](plans/phase_1/baseline/baseline-spec.md)에 [평가 32건과 비교 22건의 대조 결과](records/experiments/detection-v2-results.md#실행별-합계-재확인)를 반영했다.

## [2026-12-24] ingest | 데이터셋 전환과 101 사본 통합

- [전환 결과](records/datasets/dataset-migration-results.md)에 실제 이동, 확인용 표본 정리, 사본 통합과 보류 사유를 기록했다.
- [용어집](GLOSSARY.md#표준-이름-읽기)에 출처, 저장 해상도, 구성, 분할과 릴리스 번호를 정리했다.
- [DVC 복구](specs/data/dvc-tracking.md#복구-순서), [학습 설정](specs/training/training-architecture.md#9-configuration-관리-구조), [이전 실행 조회](specs/tracking/mlflow-tracking-spec.md), [FiftyOne 등록](specs/evaluation/qualitative-evaluation.md#fiftyone-저장-뷰)을 현재 경로와 대조했다.

## [2026-12-24] ingest | 데이터셋 릴리스와 실행 입력

- 생성: [ADR-0013](specs/adr/adr-0013-dataset-release-identity.md)에 기존 실행의 보존과 식별 정책을 기록했다.
- 갱신: [목차](index.md)에 [식별 지침](specs/data/dataset-identity.md)과 [전환 계획](plans/phase_2/data/dataset-migration-plan.md)을 연결했다.

## [2026-12-24] ingest | 보행자 검출 5종의 v2 정량 평가

- 생성: [v2 정량 평가와 오류 분석](records/experiments/detection-v2-results.md)에 혼합·110 전용 32건의 지표, 목표 격차와 오류 분포를 기록했다.
- 갱신: [평가 이력](records/experiments/baseline-evaluation-report.md), [학습 비교](records/experiments/baseline-comparison-e50.md), [코드 검토](records/experiments/evaluation-code-review.md)에 후속 결과를 연결했다.
- 갱신: [overview](overview.md), [index](index.md)에 최신 검증 결과를 연결했다.

## [2026-12-23] ingest | 객체 검출과 알람 평가의 지표 적용 범위

- 갱신: [evaluation-spec](plans/phase_2/evaluation/evaluation-spec.md#필수-보고와-선택-분석)에 필수 보고와 합격 판정을 구분하고 특이도의 적용 근거를 적었다.
- 갱신: [GLOSSARY](GLOSSARY.md#평가-지표)와 [목차](index.md)에 FPPI와 LAMR을 추가했다.

## [2026-12-23] ingest | KISA 지능형 CCTV 인증 기준과 시험 영상 구성

- 갱신: [evaluation-spec](plans/phase_2/evaluation/evaluation-spec.md#kisa-인증-기준과-프로젝트-적용-범위)에 방식별 적용 항목과 국문·영문 기준 차이를 기록했다.
- 갱신: [GLOSSARY](GLOSSARY.md#평가-지표)에 검출 영역 정확도와 프레임 검출률을 추가하고 [목차](index.md)를 갱신했다.

## [2026-12-23] ingest | 최종 솔루션 알람 평가 용어

- 갱신: [GLOSSARY](GLOSSARY.md#최종-솔루션의-알람-평가), [index](index.md)에 특이도와 알람 평가 용어를 추가했다.

## [2026-12-23] ingest | 최종 솔루션 특이도 시험 제안

- 갱신: [evaluation-spec](plans/phase_2/evaluation/evaluation-spec.md#32-최종-솔루션-특이도-평가-perf-004)에 PERF-004 판정 단위, NEG-001~010, 단계별 목표와 독립 표본 수를 추가했다.
- 갱신: [overview](overview.md), [index](index.md)에 현장 오경보 허용량과 특이도 시험 설계를 연결했다.

## [2026-12-23] ingest | 잔존보행자 Vision AI 최소 성능 기준 제안

- 갱신: [evaluation-spec](plans/phase_2/evaluation/evaluation-spec.md#31-잔존보행자-vision-ai-최소-성능-기준-제안)에 사용자 제안 PERF-001~005, 검수 조건과 판정 예시를 추가했다.
- 갱신: [baseline-spec](plans/phase_1/baseline/baseline-spec.md), [overview](overview.md), [index](index.md)에서 후보 비교와 납품 검수를 구분했다.

## [2026-12-22] schema | 가공 데이터 경로 분리

- [전체 데이터와 표본](../../README.md#가공-데이터-경로)을 full과 smoke로 구분했다. 기존 루트 링크를 제거하고 학습 YAML과 검수 서비스의 마운트를 수정했다.
- [DVC 복원 절차](specs/data/dvc-tracking.md#2분할-v2)와 [검증 기록](records/experiments/baseline-evaluation-report.md#2분할-v2-검증-결과)에 경로 이관 전후의 해시를 구분했다.

## [2026-12-22] schema | 110 학습 라벨 보정 v3

- [110 v3](specs/data/dvc-tracking.md#110-학습-라벨-보정-v3)에 학습 박스 12개 추가와 1개 삭제를 반영했다. v2 검증 라벨을 유지하고 DVC에서 10개 파일을 복원해 대조했다.
- [FiftyOne](../../README.md#보정된-v3-확인)에 검수 이력과 보정된 정답을 따로 조회하는 방법을 기록했다.

## [2026-12-22] schema | 학습 최고점 복원과 MLflow 중복 가중치 정리

- 12월 21일 [DVC 복원](specs/data/dvc-tracking.md#12-100에폭-최고점-복원) 후 기존 5건의 MLflow 가중치 사본만 운영 경로에서 제외했다. [이관 검증과 백업](records/experiments/baseline-evaluation-report.md#아티팩트-이관-결과)에 결과를 기록했다.
- [학습 구조](specs/training/training-architecture.md), [재개](specs/training/training-logging-design.md), [실험 기록](specs/tracking/experiment-classification-log-design.md)과 [MLflow](specs/tracking/mlflow-tracking-spec.md#53-artifacts)에 선택적 체크포인트 업로드와 그림 경로를 반영했다.
- [코드 검토](records/experiments/evaluation-code-review.md)의 소스 링크를 갱신했다.
- [평가 구조](specs/evaluation/eval-inference-architecture.md), [프로토콜](specs/evaluation/evaluation-protocol.md), [정량 평가](specs/evaluation/quantitative-evaluation.md), [README](../../README.md), [목차](index.md), [개요](overview.md)에 파일 위치를 반영했다.

## [2026-12-21] query | outputs·MLflow·FiftyOne의 기록 위치와 재평가 전 현황

- [실험 기록 규격](specs/tracking/experiment-classification-log-design.md#7-outputs와-mlflow-fiftyone에서-실행-찾기)에 세 시스템의 역할과 저장 위치, 실행 ID 대조 절차, 검수 뷰가 보이지 않을 때의 확인 순서를 정리했다.
- [평가 보고서](records/experiments/baseline-evaluation-report.md#재평가-전-저장-현황)에 저장 용량, 기존 학습 5건, 모델 버전 9개와 110 전용 검수 뷰 5개를 기록했다. v2 모델 평가와 비교는 대기 중이다.
- [개요](overview.md#52-결과와-기록), [목차](index.md), [README](../../README.md#실행-폴더와-로그)에 조회 경로를 연결했다.

## [2026-12-21] lint | 외부 가중치 참조 정리

- [DVC 추적 문서](specs/data/dvc-tracking.md#1-추적-대상)에서 삭제된 지침 링크를 걷어내고 학습 설정과 평가 레지스트리를 연결했다.
- [가중치 등록 절차](specs/data/dvc-tracking.md#2-명령)에 외부 원본과 학습 가중치의 출처 기록을 구분했다.

## [2026-12-21] schema | 실험 그룹과 개별 실행의 식별 기준 승인

- [ADR-0012](specs/adr/adr-0012-experiment-and-run-identity.md)에 2026-12-20부터 적용한 실험 그룹과 실행명, MLflow·FiftyOne 연결 기준을 기록했다.
- [ADR-0009](specs/adr/adr-0009-experiment-classification-and-log-separation.md)와 [ADR-0011](specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md)의 상태를 `대체됨`으로 변경했다. 당시 맥락·선택지·결정·결과는 보존했다.
- [목차](index.md), [개요](overview.md#6-주요-결정), [실험 분류](specs/tracking/experiment-classification-log-design.md#31-experiment-생성분리-기준), [MLflow 기록 규격](specs/tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)에 새 결정 기록을 연결했다.

## [2026-12-21] query | 위키 전반의 작업 안내와 검증 예시 정리

- [기술 문서 작성 입문](https://datawhalechina.github.io/easy-vibe/ko-kr/appendix/9-engineering-excellence/technical-writing.html)을 참고했다.
  [목차](index.md)와 [개요](overview.md)에서 작업별 시작점과 확인할 결과를 연결했다.
- 계획은 [실험별 대조군](plans/phase_1/experiments/aihub-110-comparison.md)과 [평가 완료 조건](plans/phase_2/evaluation/evaluation-spec.md#4-완료-조건)을 구분했다.
  [API 설계](plans/phase_2/inference/inference-api-spec.md)에 제안 요청과 오류별 확인 절차를 추가했다.
- 스펙은 [데이터 복원](specs/data/dvc-tracking.md#2분할-v2), [학습 재개](specs/training/training-logging-design.md#재개-설정-이력), [설정 차이](specs/tracking/experiment-classification-log-design.md#92-비교-규칙과-무시-키), [평가 비교](specs/evaluation/evaluation-protocol.md#10-비교-규칙)의 확인 방법을 보완했다.
- 기록은 [원본 라벨 대응](records/datasets/aihub-110-child-zone.md#3-파일-대응), [학습 최고점 계산](records/experiments/baseline-comparison-e50.md#실행과-가중치-찾기), [학습용·평가용 모델 ID](records/libreyolo/libreyolo-models.md)를 예시로 설명했다.
- [설계 템플릿](.templates/design-spec-template.md)과 [결정 기록 템플릿](.templates/adr-template.md)에 독자, 제약, 예외와 검증 근거를 작성하는 방법을 추가했다.

## [2026-12-21] query | 학습 기록과 평가 지표 읽기

- [LibreYOLO 학습 지표](records/libreyolo/libreyolo-metrics.md)에서 변환 전후의 파일과 지표 이름을 구분했다.
- [용어집](GLOSSARY.md#평가-지표)에 정밀도·재현율·F1 계산 예시와 `null` 조건을 추가했다.

## [2026-12-20] lint | 검증셋 공통 표본과 평가 재현 조건 확인

- [평가 보고서](records/experiments/baseline-evaluation-report.md#두-검증셋의-110-표본-중복)에 두 검증셋의 공통 이미지 2,661장과 정답 상자 9,817개를 기록했다. 학습셋 대조와 구분했다.
- [평가 프로토콜](specs/evaluation/evaluation-protocol.md#10-비교-규칙)과 [코드 검토](records/experiments/evaluation-code-review.md)에 자동 검사 범위와 별도 확인 항목을 명시했다.
- [메타데이터 고정](specs/data/metadata-schema.md#비교할-메타데이터-고정), [기존 예측 재사용](specs/evaluation/eval-inference-architecture.md#기존-예측-재사용)과 [평가 명령](../../README.md#기존-가중치-평가)을 보완했다.
- [MLflow](specs/tracking/mlflow-tracking-spec.md#기존-학습-이관-2026-12-20), [학습 로그](specs/training/training-logging-design.md), [학습 구조](specs/training/training-architecture.md)에서 이관한 5건과 신규 로거의 설정·곡선·자원 기록을 구분했다.
- [실험 분류](specs/tracking/experiment-classification-log-design.md#31-experiment-생성분리-기준)에서 ADR-0009·0011과 현행 규격을 대조하고 [목차](index.md)와 [개요](overview.md)에 연결했다.

## [2026-12-20] lint | v2 평가 절차와 실험 기록 전반 대조

- [목차](index.md), [개요](overview.md), [용어집](GLOSSARY.md), [실행 안내](../../README.md)에 기존 모델 평가 순서와 결과 조회 방법을 반영했다.
- [분할 계획](plans/phase_0/data/dataset-split-plan.md), [110 조사](records/datasets/aihub-110-child-zone.md), [메타데이터](specs/data/metadata-schema.md), [DVC](specs/data/dvc-tracking.md)에 train 유지, 공유 이미지와 시간대 한계를 명시했다.
- [기준선](plans/phase_1/baseline/baseline-spec.md), [Phase 2 계획](plans/phase_2/roadmap/phase2-plan.md), [요구사항](plans/phase_2/evaluation/evaluation-spec.md), [오류 분석](plans/phase_2/evaluation/error-analysis-strategy.md), [API 설계](plans/phase_2/inference/inference-api-spec.md)에서 실측과 제안을 구분했다.
- [모델 기록](records/libreyolo/libreyolo-models.md), [학습 구조](specs/training/training-architecture.md), [학습 로그](specs/training/training-logging-design.md), [조회 절차](plans/phase_1/tracking/training-naming-plan.md)에 타임스탬프 경로와 첫 50에폭 최고점을 반영했다.
- [MLflow](specs/tracking/mlflow-tracking-spec.md)와 [실험 분류](specs/tracking/experiment-classification-log-design.md)에서 학습·평가·비교의 ID와 저장 항목을 대조했다.
- [코드 검토](records/experiments/evaluation-code-review.md)의 소스 링크를 갱신했다.
- [평가 구조](specs/evaluation/eval-inference-architecture.md), [프로토콜](specs/evaluation/evaluation-protocol.md), [정량 평가](specs/evaluation/quantitative-evaluation.md), [정성 평가](specs/evaluation/qualitative-evaluation.md)에서 파일 경로, 사례 표와 FiftyOne 검수 범위를 바로잡았다.
- 학습 5건의 진행 이력과 MLflow ID, 가중치 9개의 해시, v2 두 버전의 입력 해시를 확인했다. 새 모델 평가는 실행하지 않았다.

## [2026-12-20] query | 기준선 연장 결과와 2분할 v2 실험 기준 대조
- 갱신: [목차](index.md), [개요](overview.md), [학습 비교](records/experiments/baseline-comparison-e50.md), [평가 보고서](records/experiments/baseline-evaluation-report.md), [코드 리뷰](records/experiments/evaluation-code-review.md)
- 갱신: [110 비교 기준](plans/phase_1/experiments/aihub-110-comparison.md), [단독 학습](plans/phase_1/experiments/aihub-110-only.md), [혼합 학습](plans/phase_1/experiments/aihub-110-mixed.md), [단계별 파인튜닝](plans/phase_1/experiments/aihub-110-finetuning.md)
- 학습 5건의 100에폭 기록과 MLflow 지표 600건을 대조했다. 비교에는 첫 50에폭 구간의 최고 가중치를 유지한다.
- 기존 혼합 데이터의 분할 간 동일 파일 27쌍을 확인했다. 혼합 v2의 110 구간과 110 전용 v2의 배경 이미지 수를 구분했다.
- 독립 v2 평가와 후속 학습은 대기 상태다. 이전 3분할 수치는 과거 기록으로 유지했다.

## [2026-12-20] schema | FiftyOne 평가·비교 뷰를 실행 시각으로 통일
- 갱신: [목차](index.md), [정성 평가](specs/evaluation/qualitative-evaluation.md#fiftyone-저장-뷰), [추론·평가 구조](specs/evaluation/eval-inference-architecture.md)
- 평가 전체는 실행 시각을 쓴다. 판정과 비교 사례에는 유형 접미사를 붙인다. 모델 ID와 실험명은 설명에서 확인한다.
- 임시 데이터셋에서 평가 2건과 비교 1건으로 뷰 10개를 검증했다. 같은 이름의 사용자 뷰와 기존 검수 라벨을 보존한다.

## [2026-12-20] schema | 데이터셋과 연구 목적별 MLflow 실험 통합
- 갱신: [목차](index.md), [개요](overview.md), [MLflow 규격](specs/tracking/mlflow-tracking-spec.md), [실험 분류](specs/tracking/experiment-classification-log-design.md)
- 갱신: [학습 구조](specs/training/training-architecture.md), [학습 기록](specs/training/training-logging-design.md), [평가 구조](specs/evaluation/eval-inference-architecture.md), [평가 보고서](records/experiments/baseline-evaluation-report.md)
- 기존 학습 5건을 `detect-person-all-640_baseline`으로 통합했다. Run ID와 타임스탬프, 학습 지표, 가중치를 유지했다.
- 새 기준선 평가와 저장한 예측의 재평가는 `<dataset>_baseline-eval`, 비교는 `<dataset>_compare`로 묶는다.

## [2026-12-20] schema | YOLO9-P2-S 0에폭 초기화 실행 정리
- 갱신: [평가 보고서](records/experiments/baseline-evaluation-report.md#부록-p2-초기화-확인)
- 별도 초기화 실행과 색인 항목을 제거했다. 100에폭 학습 결과와 평가용 가중치는 유지했다.

## [2026-12-20] schema | 실행별 weights 경로와 추론용 모델 내보내기
- 갱신: [목차](index.md), [개요](overview.md), [DVC](specs/data/dvc-tracking.md), [학습 구조](specs/training/training-architecture.md), [학습 기록](specs/training/training-logging-design.md)
- 갱신: [추론 구조](specs/evaluation/eval-inference-architecture.md), [평가 규격](specs/evaluation/evaluation-protocol.md), [실험 분류](specs/tracking/experiment-classification-log-design.md), [MLflow](specs/tracking/mlflow-tracking-spec.md), [모델](records/libreyolo/libreyolo-models.md), [평가 보고서](records/experiments/baseline-evaluation-report.md)
- 실제 실행 폴더 6개의 가중치를 `weights/`에 통합했다. 이관 전후 가중치 75개의 SHA-256과 MLflow 지표 479,218건이 같았다.
- 혼합 v2 검증 이미지 3장씩 모델 5개를 비교했다. 원본과 내보낸 모델의 검출 수, 클래스, 상자 좌표와 점수가 일치했다. 임시 사본은 정리했다.
- MLflow Serving과 Jetson 최적화는 보류했다.

## [2026-12-20] schema | 평가용 최고점 DVC 등록과 이관용 백업 삭제
- 갱신: [목차](index.md), [개요](overview.md), [DVC 추적](specs/data/dvc-tracking.md), [학습 기록](specs/training/training-logging-design.md), [평가 보고서](records/experiments/baseline-evaluation-report.md)
- `best-epoch-0050.pt` 5개를 등록했다. 별도 캐시에서 가중치 14개를 복원해 SHA-256을 확인했다.
- [이관용 백업 5개](../../README.md#이전-기록-복구)를 삭제했다. 활성 가중치 75개와 실행 기록 17개의 해시는 그대로다.

## [2026-12-20] schema | 외부 사전학습 모델과 실행별 학습 종료본 분리
- 갱신: [목차](index.md), [개요](overview.md), [DVC 추적](specs/data/dvc-tracking.md), [모델](records/libreyolo/libreyolo-models.md), [평가 보고서](records/experiments/baseline-evaluation-report.md)
- 갱신: [학습 구조](specs/training/training-architecture.md), [학습 기록](specs/training/training-logging-design.md), [평가 구조](specs/evaluation/eval-inference-architecture.md), [평가 규격](specs/evaluation/evaluation-protocol.md), [MLflow](specs/tracking/mlflow-tracking-spec.md), [실험 분류](specs/tracking/experiment-classification-log-design.md)
- 외부 원본 4개는 `weights/Libre*.pt`에서 읽는다. 50에폭 종료본 5개는 각 학습 실행의 `checkpoints/last-epoch-0050.pt`에 보존했다.
- DVC로 9개를 복원해 해시를 대조했다. 평가용 최고점 가중치와 MLflow 지표는 그대로 유지했다.

## [2026-12-20] schema | 두 평가의 독립 비교 실행
- 갱신: [목차](index.md), [실행 구조](specs/evaluation/eval-inference-architecture.md), [프로토콜](specs/evaluation/evaluation-protocol.md), [정량 평가](specs/evaluation/quantitative-evaluation.md), [정성 평가](specs/evaluation/qualitative-evaluation.md), [MLflow](specs/tracking/mlflow-tracking-spec.md), [평가 보고서](records/experiments/baseline-evaluation-report.md)
- 완료된 평가 두 건을 재사용한다. 전체 AP 변화와 이미지별 F1, 배경 FP 변화를 구분하고 두 모델의 출처를 저장한다.

## [2026-12-20] schema | 실행 시각과 비교 기준, 지표 통합
- 갱신: [목차](index.md), [개요](overview.md), [MLflow](specs/tracking/mlflow-tracking-spec.md), [실험 분류](specs/tracking/experiment-classification-log-design.md), [DVC](specs/data/dvc-tracking.md)
- 갱신: [학습 구조](specs/training/training-architecture.md), [학습 기록](specs/training/training-logging-design.md), [모델](records/libreyolo/libreyolo-models.md), [지표](records/libreyolo/libreyolo-metrics.md)
- 갱신: [평가 보고서](records/experiments/baseline-evaluation-report.md), [평가 규격](specs/evaluation/evaluation-protocol.md), [실행 흐름](specs/evaluation/eval-inference-architecture.md), [정량 평가](specs/evaluation/quantitative-evaluation.md), [정성 평가](specs/evaluation/qualitative-evaluation.md), [2단계 계획](plans/phase_2/roadmap/phase2-plan.md)
- 학습과 검증을 에폭별로 통합하고 원본과 같은 MLflow 별칭 350개를 정리했다. 가중치 65개와 사전학습·종료본 9개의 해시를 확인했다.

## [2026-12-20] schema | 640 해상도 2분할 v2의 DVC 버전
- 갱신: [목차](index.md), [DVC 추적](specs/data/dvc-tracking.md)
- 혼합·110 v2 라벨과 YAML을 등록하고 110 가공 이미지 원본을 캐시에 보존했다. 공유 이미지 복원 절차를 적었다.

## [2026-12-20] schema | 학습 경로 호환 링크 제거와 모델 ID 변경
- 갱신: [목차](index.md), [평가 프로토콜](specs/evaluation/evaluation-protocol.md), [추론·평가 구조](specs/evaluation/eval-inference-architecture.md), [MLflow 규격](specs/tracking/mlflow-tracking-spec.md), [실험 분류](specs/tracking/experiment-classification-log-design.md)
- 갱신: [추론 API](plans/phase_2/inference/inference-api-spec.md), [오류 분석](plans/phase_2/evaluation/error-analysis-strategy.md), [평가 보고서](records/experiments/baseline-evaluation-report.md)
- 학습 폴더의 번호 링크 6개를 제거했다. 학습 모델 5개의 ID는 로컬 실행 UUID 앞 8자를 사용한다. [변경 전 백업](../../README.md#이전-기록-복구)에 경로와 ID 대응표를 보존했다.

## [2026-12-20] schema | 학습 실행, 검증 실행, 데이터 검수 경로 분리
- 갱신: [개요](overview.md), [목차](index.md), [학습 기록](specs/training/training-logging-design.md), [학습 구조](specs/training/training-architecture.md), [MLflow 규격](specs/tracking/mlflow-tracking-spec.md), [실험 분류](specs/tracking/experiment-classification-log-design.md)
- 갱신: [2단계 계획](plans/phase_2/roadmap/phase2-plan.md), [추론·평가 구조](specs/evaluation/eval-inference-architecture.md), [평가 프로토콜](specs/evaluation/evaluation-protocol.md), [정량 평가](specs/evaluation/quantitative-evaluation.md), [평가 보고서](records/experiments/baseline-evaluation-report.md)
- 학습 실행 6개를 `train/`에 옮기고 MLflow 학습 5건과 가중치 참조를 맞췄다. 추론과 평가의 기본 경로는 `valid/`다.
- FiftyOne 검수표는 `data/train/`, v2 데이터 검사 및 누출 검증 보고서는 `data/valid/`에 보존했다.

## [2026-12-20] schema | 조건별 실험과 한국 시간 실행명으로 이관
- 갱신: [MLflow 규격](specs/tracking/mlflow-tracking-spec.md), [실험 분류](specs/tracking/experiment-classification-log-design.md), [학습 기록](specs/training/training-logging-design.md), [학습 구조](specs/training/training-architecture.md), [평가 구조](specs/evaluation/eval-inference-architecture.md)
- 갱신: [평가 보고서](records/experiments/baseline-evaluation-report.md), [정량 평가](specs/evaluation/quantitative-evaluation.md), [정성 평가](specs/evaluation/qualitative-evaluation.md), [목차](index.md), [용어집](GLOSSARY.md)
- 기존 실행 6개와 MLflow 학습 5건을 이관했다. 검수 DB에는 110 v2를 등록했다.
- 구 실행·검수 DB는 복구본에 보관한다. 기존 체크포인트는 경로와 내용을 대조했다.

## [2026-12-20] schema | 중복 촬영 묶음을 제외한 2분할 v2와 실행 기록 정리
- 갱신: [개요](overview.md), [분할 계획](plans/phase_0/data/dataset-split-plan.md), [평가 보고서](records/experiments/baseline-evaluation-report.md), [평가 프로토콜](specs/evaluation/evaluation-protocol.md), [정량 평가](specs/evaluation/quantitative-evaluation.md), [정성 평가](specs/evaluation/qualitative-evaluation.md)
- 갱신: [추론·평가 구조](specs/evaluation/eval-inference-architecture.md), [실행명](specs/tracking/experiment-classification-log-design.md), [MLflow 규격](specs/tracking/mlflow-tracking-spec.md), [목차](index.md)
- 학습 원본과 체크포인트를 유지했다. 혼합 val에서 380장, 110 전용 val에서 2,611장을 제외했다.
- 새 추론과 평가의 결과 루트를 `eval/`로 통일했다. 이전 실행을 정리하고 FiftyOne 검수표를 보존했다.

## [2026-12-20] schema | 2분할 데이터셋 이름 정리

- [개요](overview.md#42-분할)와 [평가 규칙](specs/evaluation/evaluation-protocol.md#4-val과-test)에 `-2split` 접미사를 적용했다.
- 데이터셋 이름과 COCO 클래스 이름을 구분한다. 클래스는 `person`이다.

## [2026-12-20] schema | train 유지와 val·test 통합

- [분할 계획](plans/phase_0/data/dataset-split-plan.md)과 [개요](overview.md#42-분할)에 2분할을 반영했다.
- [평가 규칙](specs/evaluation/evaluation-protocol.md#4-val과-test)에 통합 검증과 학습 지표의 의미를 적었다.
- 기존 데이터셋 10개의 train JSON은 각각 변환본과 SHA-256이 같다.

## [2026-12-19] schema | 최종 평가 기준값 검사와 지연 측정 조건 비교
- 갱신: [evaluation-protocol](specs/evaluation/evaluation-protocol.md), [eval-inference-architecture](specs/evaluation/eval-inference-architecture.md), [evaluation-code-review](records/experiments/evaluation-code-review.md)

## [2026-12-19] query | LibreYOLO 추론·평가 코드 리뷰
- 근거: 사용자가 제공한 멘토링 발췌와 `feat/phase2-eval`의 `da71b08`을 대조했다.
- 생성: [evaluation-code-review](records/experiments/evaluation-code-review.md)
- 갱신: [index](index.md)

## [2026-12-19] schema | 학습 연장 재시도와 이미지 출력 제거 반영

- [학습 실행 기록 설계](specs/training/training-logging-design.md#학습-연장)에 기록 후 설정을 쓰는 순서, 같은 값 재시도, `best.pt` 보존 조건, 바꾼 값의 반영 확인을 적었다.
- [평가·추론 구조](specs/evaluation/eval-inference-architecture.md)와 [학습 구조](specs/training/training-architecture.md)에서 상자 그리기와 이미지 출력 폴더를 뺐다. `utils.visualizer`는 `src`에서 쓰지 않는다고 적었다.

## [2026-12-18] schema | P2 0에폭 이력 보존과 v2 가중치 메타데이터 정리

- [평가 보고서 부록](records/experiments/baseline-evaluation-report.md#v1에서-제외한-p2-가중치-기록)에 출처, 해시, 클래스와 헤드 초기화 범위를 남겼다.
- [DVC 추적](specs/data/dvc-tracking.md)에 v1 4개와 v2 5개의 기준을 기록했다.

## [2026-12-18] schema | P2 성능 비교 기준을 학습한 YOLO9-S로 변경

- [평가 보고서 7절](records/experiments/baseline-evaluation-report.md#7-yolo9-s와-yolo9-p2-s-비교)에 검증과 테스트 차이를 기록했다.
- 0에폭 결과는 초기화 확인용 부록으로 옮겼다.

## [2026-12-18] schema | P2 헤드 변형 모델의 0에폭 비교 분리

- [평가 보고서](records/experiments/baseline-evaluation-report.md)에 공통 층의 대조 결과를 기록했다.
- [평가 규칙](specs/evaluation/evaluation-protocol.md)과 [학습 비교](records/experiments/baseline-comparison-e50.md)에 P2 초기화 조건을 구분했다.

## [2026-12-18] schema | FiftyOne 검수 App을 `scripts/review/fiftyone/`으로 분할

- 분할: `scripts/review/fiftyone_app.py`(535줄)를 `app.py`(진입점), `common.py`(설정 상수와 공용 헬퍼), `ground_truth.py`(데이터셋 등록), `results.py`(모델별 판정)로 나눴다. 함수 본문은 그대로다.
- import는 `app` → `ground_truth`·`results` → `common` 한 방향이다. 세 모듈은 logger `fiftyone_review`를 함께 쓰고 `app.main()`이 출력을 설정한다.
- 연결: compose가 폴더를 `/review`로 읽기 전용 연결한다. 이미지에 `PYTHONPATH=/`와 `PYTHONDONTWRITEBYTECODE=1`을 추가했다. `review_results.py`는 `/review_results.py` 그대로다.
- 확인: 재시작 후 기존 데이터셋과 모델 5개의 결과를 다시 만들지 않고 재사용했다.
- 갱신: README의 검수 App 경로

## [2026-12-18] schema | 남은 진입점에 `exit_on_error` 적용

- 적용: `compare_models`, `extract_child_frames`, `propose_splits`.
- `compare_models`는 `run_a`나 `run_b`가 없으면 종료 코드 2로 끝난다.
- `extract_child_frames`는 결과를 `print` 대신 로그로 남긴다.
- 갱신: [training-architecture](specs/training/training-architecture.md)

## [2026-12-18] schema | 전처리 진입점의 오류 종료 처리를 `_common`으로 모음

- 추가: `scripts/_common/cli.py`에 `exit_on_error`와 `command_line`을 추가했다.
- 적용: `build_coco`, `build_raw_manifest`, `build_metadata`, `validate_dataset`, `resize_dataset`. 종료 코드와 오류 메시지는 그대로다.
- 갱신: [training-architecture](specs/training/training-architecture.md)

## [2026-12-18] schema | scripts 공통 코드를 `_common/cli.py`로 이동

- 이동: `scripts/_common.py` → `scripts/_common/cli.py`. `_common/__init__.py`가 이름을 다시 내보내서 기존 import는 그대로 쓴다.
- 갱신: [training-architecture](specs/training/training-architecture.md)

## [2026-12-15] query | AI Hub 110 중심 학습 실험 설계

- 생성: [aihub-110-comparison](plans/phase_1/experiments/aihub-110-comparison.md), [aihub-110-only](plans/phase_1/experiments/aihub-110-only.md), [aihub-110-mixed](plans/phase_1/experiments/aihub-110-mixed.md), [aihub-110-finetuning](plans/phase_1/experiments/aihub-110-finetuning.md)
- 갱신: [index](index.md)
- 세 방법의 비교 조건을 정리했다. 학습은 시작하지 않았다.

## [2026-12-15] schema | Phase별 계획을 주제 폴더로 분리

- 이동: Phase 0의 계획 1개, Phase 1의 계획 7개, Phase 2의 계획 4개를 주제 7개로 나눴다.
- 갱신: [위키 규칙](AGENTS.md), [계획 규칙](plans/AGENTS.md), [목차](index.md), 템플릿과 관련 문서의 링크 및 출처 경로.

## [2026-12-15] schema | 기록을 주제 폴더로 분리

- 규칙: `records/` 안에 주제 폴더 3개를 두었다. 폴더는 `index.md`의 기록 중분류와 같다.
- 이동:
  - `experiments/`: [baseline-comparison-e50](records/experiments/baseline-comparison-e50.md), [baseline-evaluation-report](records/experiments/baseline-evaluation-report.md)
  - `datasets/`: [aihub-101-cctv](records/datasets/aihub-101-cctv.md), [aihub-095-accident](records/datasets/aihub-095-accident.md), [aihub-110-child-zone](records/datasets/aihub-110-child-zone.md)
  - `libreyolo/`: [libreyolo-models](records/libreyolo/libreyolo-models.md), [libreyolo-dataset-formats](records/libreyolo/libreyolo-dataset-formats.md), [libreyolo-metrics](records/libreyolo/libreyolo-metrics.md), [libreyolo-mlflow](records/libreyolo/libreyolo-mlflow.md), [libreyolo-model-reference](records/libreyolo/libreyolo-model-reference.md)
- 생성: [records/AGENTS.md](records/AGENTS.md) — 주제 폴더 규칙.
- 갱신: [wiki/AGENTS.md](AGENTS.md) — 폴더 구조, 하위 폴더 예외, 목차 형식, 경로 예시.
- 갱신: [index.md](index.md) — 기록 중분류와 폴더의 대응을 적었다.
- 갱신: 옮긴 기록을 가리키는 링크와 `sources`를 고쳤다. 승인 ADR은 경로만 고쳤다. 바뀐 페이지는 버전을 올렸다.

## [2026-12-15] schema | 승인 ADR의 링크 경로 수정 예외 추가

- 규칙: 링크한 파일이 옮겨지면 승인 ADR의 링크와 `sources` 경로만 고칠 수 있다. 버전 규칙을 따른다.
- 배경: 계획·스펙 폴더를 옮기며 승인 ADR 0001, 0002, 0008, 0009, 0011의 경로를 고쳤다. 결정 내용은 바꾸지 않았다.
- 갱신: [wiki/AGENTS.md](AGENTS.md) — "결정 기록 (ADR)" 절.

## [2026-12-15] schema | 스펙을 주제 폴더로 분리

- 규칙: `specs/` 안에 주제 폴더 4개를 두었다. 폴더는 `index.md`의 스펙 중분류와 같다.
- 이동:
  - `data/`: [raw-manifest](specs/data/raw-manifest.md), [dvc-tracking](specs/data/dvc-tracking.md), [metadata-schema](specs/data/metadata-schema.md)
  - `training/`: [training-architecture](specs/training/training-architecture.md), [training-logging-design](specs/training/training-logging-design.md)
  - `evaluation/`: [eval-inference-architecture](specs/evaluation/eval-inference-architecture.md), [evaluation-protocol](specs/evaluation/evaluation-protocol.md), [quantitative-evaluation](specs/evaluation/quantitative-evaluation.md), [qualitative-evaluation](specs/evaluation/qualitative-evaluation.md)
  - `tracking/`: [mlflow-tracking-spec](specs/tracking/mlflow-tracking-spec.md), [experiment-classification-log-design](specs/tracking/experiment-classification-log-design.md)
- 갱신: [specs/AGENTS.md](specs/AGENTS.md) — "주제 폴더" 절을 넣었다.
- 갱신: [wiki/AGENTS.md](AGENTS.md) — 폴더 구조, 하위 폴더 예외, 목차 형식.
- 갱신: [index.md](index.md) — 스펙 중분류에 폴더 이름을 적었다.
- 갱신: 옮긴 스펙을 가리키는 링크와 `sources`를 고쳤다. 바뀐 페이지는 버전을 올렸다.
- 미반영: `src/data/metadata.py` 3행 주석이 옛 경로를 가리킨다. 코드라서 고치지 않았다.

## [2026-12-15] schema | 계획을 Phase 폴더로 나누고 상태 추가

- 규칙: `plans/` 안에 `phase_0`~`phase_2` 폴더를 두었다. 계획은 주된 Phase 폴더에 둔다.
- 규칙: 계획 frontmatter에 `status`(`대기`, `진행`, `완료`, `보류`)를 적는다.
- 생성: [plans/AGENTS.md](plans/AGENTS.md) — Phase 폴더와 상태 규칙.
- 이동과 상태:
  - `phase_0`: [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md) 진행. 열린 항목 5개.
  - `phase_1`: [training-logging-plan](plans/phase_1/tracking/training-logging-plan.md) 완료. W1~W10 완료.
  - `phase_1`: [training-naming-plan](plans/phase_1/tracking/training-naming-plan.md) 완료. 2차 구현과 검증 기록.
  - `phase_1`: [baseline-spec](plans/phase_1/baseline/baseline-spec.md) 진행. 열린 항목 7개. `phase`는 `[1, 2]`다.
  - `phase_2`: [phase2-plan](plans/phase_2/roadmap/phase2-plan.md) 진행. 문서가 모두 초안이다.
  - `phase_2`: [evaluation-spec](plans/phase_2/evaluation/evaluation-spec.md) 진행. phase2-plan을 따른다.
  - `phase_2`: [inference-api-spec](plans/phase_2/inference/inference-api-spec.md) 진행. 열린 항목 3개.
  - `phase_2`: [error-analysis-strategy](plans/phase_2/evaluation/error-analysis-strategy.md) 대기. 후속 실험 8건 미실행.
- 갱신: [index.md](index.md) — 계획을 Phase 중분류로 나누고 상태를 앞에 적었다.
- 갱신: [wiki/AGENTS.md](AGENTS.md) — 폴더 구조, 하위 폴더 예외, `status` 필드, 목차 형식.
- 갱신: 설계 템플릿에 `status: 대기`를 넣었다.
- 갱신: 옮긴 계획을 가리키는 링크와 `sources`를 고쳤다. 바뀐 페이지는 버전을 올렸다.

## [2026-12-15] schema | "코드와 문서" 규칙을 specs 스키마로 이동

- 규칙: "코드와 문서" 절을 `specs/AGENTS.md`로 옮겼다. 내용은 바꾸지 않았다.
- 생성: [specs/AGENTS.md](specs/AGENTS.md) — `specs/` 페이지 규칙.
- 갱신: [wiki/AGENTS.md](AGENTS.md)
  - 절을 지우고 링크 2곳을 새 파일로 고쳤다.
  - 폴더 구조에 `specs/AGENTS.md`를 넣었다.
  - 합의 예외와 버전 제외 대상에 이 파일을 넣었다.

## [2026-12-15] schema | docs 스키마를 줄이고 위키 규칙을 위키 스키마로 이동

- 규칙: `docs/AGENTS.md`에는 `raw/`와 `wiki/`의 소유와 규칙만 둔다.
- 규칙: "코드와 문서"와 "글쓰기 규칙" 절을 옮겼다. 내용은 바꾸지 않았다.
- 규칙: 역할 분담, ADR 공동 작성, 스키마 합의 규칙을 옮겼다.
- 갱신: [docs/AGENTS.md](../AGENTS.md) — 폴더 2개의 표만 남겼다.
- 갱신: [wiki/AGENTS.md](AGENTS.md) — 첫머리에 역할과 예외를 넣었다.
  - 두 절을 "Wiki 구조" 앞에 넣었다.
  - "코드와 문서" 링크 2곳을 같은 파일 안으로 고쳤다.

## [2026-12-15] schema | 위키를 계획·스펙·기록으로 재구성

- 규칙: 위키의 최상위 폴더를 Phase에서 문서 목적으로 바꿨다.
  - `plans/`: 요구사항, 작업 계획, 개선 전략
  - `specs/`: 현재 구조, 코드, 규격. ADR은 `specs/adr/`에 둔다.
  - `records/`: 실험 결과, 데이터셋·라이브러리 조사
- 규칙: Phase 폴더(`phase_0`~`phase_3`)와 `requirements/`를 없앴다. Phase는 frontmatter의 `phase`에 적는다.
- 규칙: `type`을 폴더에 맞췄다. `plan`, `spec`, `adr`, `record`, `overview`, `glossary`를 쓴다.
- 규칙: 목차 대분류를 `공통`, `계획`, `스펙`, `기록`으로 바꿨다.
- 이동: `docs/adr/`를 [specs/adr/](specs/adr/)로, `docs/GLOSSARY.md`를 [GLOSSARY](GLOSSARY.md)로 옮겼다.
- 이동: 사용자가 `docs/.templates/`를 `wiki/.templates/`로 옮겼다. 템플릿의 경로와 `phase`를 고쳤다.
- 생성: [wiki/AGENTS.md](AGENTS.md) — `docs/AGENTS.md`에서 위키 구조, 페이지 규칙, ADR, 작업 흐름을 옮겼다.
- 갱신: [docs/AGENTS.md](../AGENTS.md) — 층 구성, 코드와 문서, 글쓰기 규칙만 남겼다.
- 갱신: [index](index.md) — 새 대분류로 다시 썼다.
- 갱신: 옮긴 페이지 41개의 링크, `sources`, `type`, `phase`, `version`, `updated`
  - 이전 기록의 링크도 새 경로로 고쳤다. 기록 내용은 그대로 두었다.
  - `tags`의 `phase-2`는 `phase`로 옮겼다.
- 갱신: 문서 밖 링크 — 루트 `AGENTS.md`, `README.md`, `weights/baseline/AGENTS.md`, `src/data/metadata.py` 주석

## [2026-12-14] schema | 글쓰기 규칙을 위키 스키마로 이동

- 규칙: ASD-STE100 문체 글쓰기 규칙을 루트 `AGENTS.md`에서 `docs/AGENTS.md`로 옮겼다. 내용은 바꾸지 않았다.
- 갱신: [docs/AGENTS.md](../AGENTS.md) — "글쓰기 규칙" 절을 "페이지 규칙" 절 뒤에 넣었다.

## [2026-12-14] schema | 문서는 코드를 따른다

- 규칙: 문서와 코드가 다르면 문서를 고친다. 코드를 문서에 맞춰 고치지 않는다.
- 갱신: [docs/AGENTS.md](../AGENTS.md) — "코드와 문서" 절을 넣었다. Lint 점검 항목에 코드와 다른 설명을 넣었다.

## [2026-12-14] query | 학습 연장 진행 상태와 기준 가중치 v2 반영

- 갱신: [overview](overview.md)
  - 2절: 50 epoch 학습 5개를 100 epoch로 늘리는 진행 상태를 적었다. 3개를 마쳤다.
  - 4.3절: DVC로 추적하는 기준 가중치를 10개(v1 5개, v2 5개)로 고쳤다.
- 갱신: [DVC 추적](specs/data/dvc-tracking.md)
  - 추적 기준 표의 기준 가중치를 10개로 고쳤다.
  - v2를 쓰는 설정이 없다고 적었다. 기준 가중치 지침(`weights/baseline/AGENTS.md`) 링크를 넣었다.
- 갱신: [로그 계층](specs/tracking/experiment-classification-log-design.md) 6.2절과 흐름도
  - 학습 가중치는 모델 레지스트리의 경로에서 읽는다. 기준선 5개는 `best_e50.pt`다.

## [2026-12-13] query | 기준 가중치 v2와 학습 연장

- 갱신: [DVC 추적](specs/data/dvc-tracking.md)
  - `weights/baseline/v2/`에 50에폭 학습 5개의 `last.pt`를 등록했다.
- 갱신: [학습 실행 기록 설계](specs/training/training-logging-design.md)
  - 재개할 때 `train.epochs`, `train.patience`를 받는 학습 연장을 적었다.
- 갱신: [학습 구조](specs/training/training-architecture.md)의 설정 우선순위에 연장 예외를 넣었다.
- 갱신: [평가 규칙](specs/evaluation/evaluation-protocol.md) 3절, [추론·평가 구조](specs/evaluation/eval-inference-architecture.md)
  - 학습 가중치 5개의 경로를 `weights/checkpoint/best_e50.pt`로 바꿨다. SHA-256은 같다.

## [2026-12-12] query | 평가 Run의 torch 버전을 추론 기록에서 읽기

- 갱신: [MLflow 기록 규격](specs/tracking/mlflow-tracking-spec.md) 7.5절
  - `env.*`는 추론 실행 환경이다. 평가 `run.json`에서 읽는다.
- 갱신: [추론·평가 구조](specs/evaluation/eval-inference-architecture.md)
  - `run.json` 키에 `libreyolo_version`, `torch_version`을 넣었다.
  - `tracking`과 `eval`은 `torch`를 불러오지 않는다.
- 기존 평가 기록에는 `torch_version`이 없다. 다시 평가하면 `env.torch`는 `unknown`이다.

## [2026-12-12] query | 단계 함수 분리를 학습·로그·정성 평가 문서에 반영

- 갱신: [추론·평가 구조](specs/evaluation/eval-inference-architecture.md)
  - 4절: 평가 중 추론은 `workflows.detection.run_inference_job`이 맡는다.
  - 5.3절: `select_cases`가 선별을 맡고 파일은 쓰지 않는다.
  - 5.5절: `data.validate`의 검사 단계와 `issues.csv` 행 순서를 적었다. 누출 검사에 카메라를 넣었다.
- 갱신: [학습 구조](specs/training/training-architecture.md)에 `_run_attempt`의 보조 함수 3개를 적었다.
- 갱신: [로그 계층](specs/tracking/experiment-classification-log-design.md)의 생성 모듈에 `workflows.detection`을 넣었다.
- 갱신: [정성 평가](specs/evaluation/qualitative-evaluation.md)에 선별과 그리기의 분리를 적었다.

## [2026-12-12] query | 추론 실행 흐름 이동과 긴 함수 분리

- [추론·평가 구조](specs/evaluation/eval-inference-architecture.md)에 바뀐 모듈 경계를 반영했다.
  - 추론 실행은 `workflows.detection`이 맡는다. `eval.pipeline`은 평가만 제어한다.
  - 이미지 루트 해석은 `data.dataset_input`, 추론 조건 변환은 `infer.schema`로 옮겼다.
  - 곡선 그리기를 `eval.plots`로 나눴다.
- 출력 파일과 `run.json` 형식은 바뀌지 않았다.

## [2026-12-12] query | 학습 재개와 가중치 관리, 평가 입력과 비교 분리

- [학습 구조](specs/training/training-architecture.md)와 [학습 실행 기록 설계](specs/training/training-logging-design.md)에 재개 잠금과 설정 비교를 반영했다.
- [추론·평가 구조](specs/evaluation/eval-inference-architecture.md)와 [로그 계층](specs/tracking/experiment-classification-log-design.md)에 레지스트리, 평가 입력과 비교 모듈을 반영했다.
- [정량 평가](specs/evaluation/quantitative-evaluation.md)에 예측 행의 검증 기준을 정리했다.

## [2026-12-12] query | 실행 흐름과 실행 기록 분리

- [학습 구조](specs/training/training-architecture.md)와 [추론·평가 구조](specs/evaluation/eval-inference-architecture.md)에 `pipeline.py` 경로를 반영했다.
- [학습 실행 기록 설계](specs/training/training-logging-design.md)에 `tracking.session`의 역할을 적었다.
- [로그 계층](specs/tracking/experiment-classification-log-design.md), [평가 절차](specs/evaluation/evaluation-protocol.md), [MLflow 기록 규격](specs/tracking/mlflow-tracking-spec.md)의 모듈 참조를 고쳤다.

## [2026-12-12] query | 학습과 평가의 실행 기록 정리

- [학습 구조](specs/training/training-architecture.md)에 로거 생성 조건과 로컬 실행 방식을 반영했다.
- [추론·평가 구조](specs/evaluation/eval-inference-architecture.md)에 공통 로그 처리와 평가 입력 공유 방식을 반영했다.

## [2026-12-12] query | 실험 기록 패키지 분리

- [학습 구조](specs/training/training-architecture.md)와 [추론·평가 구조](specs/evaluation/eval-inference-architecture.md)에 `src/tracking/`을 반영했다.
- [MLflow 기록 규격](specs/tracking/mlflow-tracking-spec.md)의 코드 링크를 갱신했다.
- 실행 경로와 MLflow 태그, 지표 이름은 유지했다.

## [2026-12-12] query | 추론과 평가의 공통 처리 정리

- [추론·평가 구조](specs/evaluation/eval-inference-architecture.md)에 공통 설정과 데이터 입출력 모듈을 반영했다.
- 지표 정의와 기준 실행의 설정 차이를 기록하는 위치를 명시했다.

## [2026-12-12] query | 실행 진입점과 처리 절차 분리

- [학습 구조](specs/training/training-architecture.md)에 전처리 단계와 학습 시작·재개 경로를 반영했다.
- [추론·평가 구조](specs/evaluation/eval-inference-architecture.md)에 추론 함수의 공유 방식과 기존 예측의 재사용 경로를 반영했다.

## [2026-12-12] query | 보행자 검출 평가 방법

- [정량 평가 방법](specs/evaluation/quantitative-evaluation.md)에 파인튜닝 전후의 전체·환경별 비교 절차를 적었다.
- [정성 평가 방법](specs/evaluation/qualitative-evaluation.md)에 검토할 장면을 고르고 원인 가설을 검증하는 절차를 적었다.
- YOLO9-P2-S 검증 결과와 이미지 4900, 5114, 5748을 예로 들었다.
- [용어집](GLOSSARY.md#평가-방법), [목차](index.md#추론평가), [읽는 순서](overview.md#9-읽는-순서)에 두 문서를 연결했다.

## [2026-12-12] query | 보행자 검출의 정량적 평가와 정성적 평가

- [용어집](GLOSSARY.md#평가-방법)에 멘토링에서 다룬 두 평가 방법을 추가했다.
- 군중 장면의 재현율 비교와 미검출 사례 검토를 예로 들었다.
- [목차](index.md#공통--개요-용어)의 용어 수를 67개로 갱신했다.

## [2026-12-12] query | 용어집에 맞춰 데이터·학습·평가 문서 정리

- [목차](index.md)와 [개요](overview.md)에서 현재 실행 방법과 이전 검증 기록을 구분했다.
- [분할 계획](plans/phase_0/data/dataset-split-plan.md)에 101과 110의 분할 단위를 구분해 적었다.
- [실행 조회](plans/phase_1/tracking/training-naming-plan.md)와 [MLflow 규격](specs/tracking/mlflow-tracking-spec.md)에 실행 유형별 경로를 반영했다.
- [기준선 정의](plans/phase_1/baseline/baseline-spec.md)와 [평가 규칙](specs/evaluation/evaluation-protocol.md)에서 기준 모델과 기준 가중치를 구분했다.
- [평가 보고서](records/experiments/baseline-evaluation-report.md)에서 최초 비교와 P2 보완 비교를 구분했다.
- [추론·평가 구조](specs/evaluation/eval-inference-architecture.md)에 검증 경로가 ADR-0011과 다른 점을 기록했다.
- [오류 분석](plans/phase_2/evaluation/error-analysis-strategy.md)에서 라벨 누락과 미검출을 구분했다.
- 후속 실험의 변경 대상 태그를 [허용 목록](../../src/tracking/schema.py)에 맞췄다.
- 가공 데이터셋 5개의 이미지 수를 `metadata.yaml`과 대조했다.
- 평가 보고서 6절의 검증·최종 평가 10행을 `outputs/runs/compare/finetuning-gains.csv`와 대조했다.

## [2026-12-12] query | 보행자 검출 용어집

- 생성: [GLOSSARY](GLOSSARY.md)
- 갱신: [개요 8절](overview.md#8-용어), [공통 목차](index.md#공통--개요-용어)
- 기존 용어 15개를 옮기고 Phase 0~2의 용어를 추가했다.
- 배경 이미지의 기준을 유효한 사람 정답 상자 수로 명시했다.

## [2026-12-12] query | 모델 5종의 파인튜닝 전후 성능

- P2 0에폭 가중치를 검증·테스트 분할에서 새로 평가했다.
- 두 COCO 평가기로 P2의 테스트 기준 AP50-95가 0임을 확인했다. [P2 기준값 재검증](records/experiments/baseline-evaluation-report.md#p2-0에폭-기준값-재검증)
- 모델별 기준 가중치와 학습 가중치를 짝지었다. [파인튜닝 전후 비교](records/experiments/baseline-evaluation-report.md#6-모델별-파인튜닝-전후-비교)

## [2026-12-12] lint | 평가 가중치 경로와 실행 안내 정정

- 학습된 모델 5개의 경로를 레지스트리와 맞췄다. [평가 대상](specs/evaluation/evaluation-protocol.md#3-평가-대상)
- Phase 2 평가 결과와 스모크 실행 조건을 반영했다. [프로젝트 개요](overview.md)
- 학습 로거 링크, MLflow 규격 버전, ADR 승인 상태와 문서 출처 정보를 고쳤다.

## [2026-12-12] query | 기준 가중치 v1 경로

- 기준 가중치 5개와 DVC 포인터를 `weights/baseline/v1/`로 옮겼다.
- 갱신: [기준 가중치 포인터](specs/data/dvc-tracking.md)

## [2026-12-11] query | 기준 가중치 4종 DVC 추적

- `dfine-s.pt`와 `rfdetr-s.pt`를 DVC에 등록했다. 기준 가중치 포인터 4개에 출처와 epoch 정보를 기록했다.
- 갱신: [DVC 추적 대상](specs/data/dvc-tracking.md), [모델별 가중치](records/libreyolo/libreyolo-models.md)

## [2026-12-11] query | 데이터 검증 결과 저장 경로

- 데이터 검증 결과는 `outputs/runs/detect/eval/data/<데이터셋>/`에 저장한다.
- 갱신: [데이터 검증 폴더](specs/evaluation/eval-inference-architecture.md), [기준 평가 결과](records/experiments/baseline-evaluation-report.md)

## [2026-12-11] query | 기준 가중치의 모델 ID 파일명

- 기준 가중치의 파일명은 `<모델 ID>.pt`다. 실행별 P2 기준 가중치는 실행 ID 폴더에 저장한다.
- 갱신: [초기 가중치](records/libreyolo/libreyolo-models.md), [DVC 포인터](specs/data/dvc-tracking.md), [평가 대상](specs/evaluation/evaluation-protocol.md)

## [2026-12-11] query | 기준 가중치와 중간 체크포인트 저장 경로

- 갱신: [기준 가중치](specs/data/dvc-tracking.md), [학습 모델](records/libreyolo/libreyolo-models.md), [학습 구조](specs/training/training-architecture.md), [평가 대상](specs/evaluation/evaluation-protocol.md), [추론 구조](specs/evaluation/eval-inference-architecture.md)
- 기준 가중치 4개를 `weights/baseline/`으로 옮겼다. 학습 5회의 중간 체크포인트 25개를 각 실행의 `weights/checkpoint/`로 옮겼다.
- 새 P2 학습은 가중치 전이 직후의 모델을 저장한다. 파일 경로와 SHA-256은 실행의 `run.json`에 기록한다.

## [2026-12-11] query | detect 실행 결과 폴더 통합 및 run 접두사·모델 우선 명명 (ADR-0011)

- 생성: [adr-0011-detect-output-hierarchy-and-run-naming](specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md) `0.1.0` (`승인`)
- 대체됨: [adr-0010-local-folder-matches-mlflow-run-name](specs/adr/adr-0010-local-folder-matches-mlflow-run-name.md) → `superseded_by: adr-0011`
- 갱신: [experiment-classification-log-design](specs/tracking/experiment-classification-log-design.md) `0.3.0`, [mlflow-tracking-spec](specs/tracking/mlflow-tracking-spec.md) `0.5.0-draft.3`, [index](index.md) `0.7.0-draft.25`
- 코드·데이터 이관: `outputs/mlflow/`를 제외한 `train`, `eval`(`compare`), `infer`, `smoke`, `valid`, `sweeps` 경로를 `outputs/runs/detect/` 아래로 통합. 접두사를 `run-NNN`으로 통일하고 `eval`·`infer`에서 `<model_short>`를 `<split>` 앞에 배치함. 기존 학습 5개·평가 19개·검증 1개 폴더, `run.json`, `configs/eval/models.yaml`, MLflow 실험 ID `2`·`3` Run Name·태그를 일괄 동기화함

## [2026-12-11] query | 로컬 실행 폴더명과 MLflow Run Name 1:1 일치 (ADR-0010)

- 생성: [adr-0010-local-folder-matches-mlflow-run-name](specs/adr/adr-0010-local-folder-matches-mlflow-run-name.md) `0.1.0` (`승인`)
- 갱신: [experiment-classification-log-design](specs/tracking/experiment-classification-log-design.md) `0.2.0`, [mlflow-tracking-spec](specs/tracking/mlflow-tracking-spec.md) `0.5.0-draft.2`, [index](index.md) `0.7.0-draft.24`
- 코드·데이터 동기화: 신규 실행 폴더가 MLflow Run Name과 동일한 이름으로 생성되도록 `rundir.claim(name_builder=...)` 추가. 기존 학습 5개·평가 19개 로컬 폴더, `run.json`, `configs/eval/models.yaml`, MLflow `local.run_dir` 태그를 1:1 동기화함

## [2026-12-11] query | ADR-0009 승인(1B·2A·3A·4A·5A·6A) 및 MLflow 기록 규격 갱신

- 승인: [adr-0009-experiment-classification-and-log-separation](specs/adr/adr-0009-experiment-classification-and-log-separation.md) `0.1.0`, [experiment-classification-log-design](specs/tracking/experiment-classification-log-design.md) `0.1.0`
- 대체됨: [adr-0006-mlflow-experiment-names](specs/adr/adr-0006-mlflow-experiment-names.md) → `superseded_by: adr-0009`
- 갱신: [mlflow-tracking-spec](specs/tracking/mlflow-tracking-spec.md) `0.5.0-draft.1`, [index](index.md) `0.7.0-draft.23`
- 확정 결정: `1B`(`person-detection/train`, `person-detection/eval` 2개, `smoke` MLflow 금지), `2A`(기존 루트 + `tr-`/`ev-`/`inf-`/`sm-`), `3A`(구조화 Run Name), `4A`(평가 아티팩트 경량화), `5A`(Dataset `MetaDataset`+`log_input`), `6A`(External `LoggedModel`+Model Registry `@champion`/`@challenger`/`@baseline-*`)

## [2026-12-11] query | MLflow 3.18.0 공식 패턴 실증 반영 (experimentKind · External LoggedModel · Alias)

- 갱신: [experiment-classification-log-design](specs/tracking/experiment-classification-log-design.md) `0.0.0-draft.3`, [adr-0009-experiment-classification-and-log-separation](specs/adr/adr-0009-experiment-classification-and-log-separation.md) `0.0.0-draft.3`, [index](index.md) `0.7.0-draft.22`
- 반영: `mlflow.experimentKind=custom_model_development`, `mlflow.source.git.*`, `mlflow.create_external_model()`(이름 점 `.` 금지 규칙), 교차 Experiment `log_metrics(model_id, dataset)`, `register_model("models:/<id>", "person-detector")` + 표준 Alias(`@champion`, `@challenger`, `@baseline-*`)
- 근거: `mlflow-onboarding`·`mlflow-docs` 스킬 및 `lab` MLflow 3.18.0 임시 SQLite 실증 실행 통과

## [2026-12-11] query | 실험 분류·로그 분리 설계에 MLflow 네이티브 Dataset·Model 규격 추가

- 갱신: [experiment-classification-log-design](specs/tracking/experiment-classification-log-design.md) `0.0.0-draft.2` — 6절 MLflow 3.18.0 네이티브 Dataset(`MetaDataset`+`log_input`)·Model(`LoggedModel`+Model Registry `person-detector` Alias) 규격 및 결정 5A/6A 추가
- 갱신: [adr-0009-experiment-classification-and-log-separation](specs/adr/adr-0009-experiment-classification-and-log-separation.md) `0.0.0-draft.2`, [index](index.md) `0.7.0-draft.21`
- 근거: `outputs/mlflow/mlflow.db` 조회(`datasets=0`, `inputs=0`, `logged_models=0`, `registered_models=0`) 및 `lab` 컨테이너 MLflow 3.18.0 API 시그니처 확인

## [2026-12-11] query | 실험 분류 기준과 학습·평가 로그 계층 분리 설계 문서

- 생성: [experiment-classification-log-design](specs/tracking/experiment-classification-log-design.md) `0.0.0-draft.1`, [adr-0009-experiment-classification-and-log-separation](specs/adr/adr-0009-experiment-classification-and-log-separation.md) `0.0.0-draft.1` (`제안`)
- 갱신: [index](index.md) `0.7.0-draft.20` — Phase 2 설계·결정 항목 추가
- 근거: `outputs/mlflow/mlflow.db` 26개 Run(`person-detection` 내 학습 7건·평가 19건 혼재 및 `run-001`~`run-007` 이름 충돌), 현재 코드 구조(`src/{data,train,infer,eval,utils}`, `configs/infer/`)
- 미확정: 결정 4건(1A/1B Experiment 구성, 2A/2B 로컬 폴더 루트, 3A/3B Run Name 상세도, 4A/4B 평가 아티팩트 경량화). 승인 전 기존 ADR-0006과 코드는 변경하지 않음

## [2026-12-11] query | 추론 설정 폴더 이름 변경

- 추론 설정을 `configs/infer/inference.yaml`로 옮겼다. [추론·평가 구조](specs/evaluation/eval-inference-architecture.md)

## [2026-12-11] query | 데이터셋 검증 결과 폴더 이름 변경

- 검증 결과 폴더를 `outputs/validation/`에서 `outputs/valid/`로 옮겼다.
- [추론·평가 구조](specs/evaluation/eval-inference-architecture.md)에 새 경로를 반영했다.

## [2026-12-11] query | 실행 스크립트 폴더 이름 변경

- 평가·추론·학습 스크립트를 `scripts/eval`, `scripts/infer`, `scripts/train`으로 옮겼다. 테스트 폴더도 같은 규칙을 따른다.
- 분할 계획을 읽는 두 스크립트에서 `utils.file_io.read_yaml`을 쓴다.
- 갱신: [학습 구조](specs/training/training-architecture.md), [추론·평가 구조](specs/evaluation/eval-inference-architecture.md), [Phase 2 계획](plans/phase_2/roadmap/phase2-plan.md), [개요](overview.md), [MLflow 기록 규격](specs/tracking/mlflow-tracking-spec.md), [기준선 정의](plans/phase_1/baseline/baseline-spec.md)

## [2026-12-11] query | src/utils 공용 함수와 의존 방향 정리

- 파일 입출력은 `utils.file_io`에 모았다. 상자 변환과 IoU는 `utils.boxes`에 둔다.
- 검증·추론·평가는 `utils.visualizer`로 상자를 그린다. 학습·평가는 `utils.logger`로 실행 로그를 남긴다.
- 갱신: [eval-inference-architecture](specs/evaluation/eval-inference-architecture.md) `0.0.0-draft.5`, [training-architecture](specs/training/training-architecture.md) `0.3.0-draft.22`
- 검증: 테스트 153개 통과. `utils`와 `data`의 의존 방향을 검사했다. 스크립트 모듈 12개와 학습 설정 출력을 확인했다.

## [2026-12-11] query | src 패키지 폴더 이름 줄이기

- 이름 변경: `src/evaluation` → `src/eval`, `src/inference` → `src/infer`, `src/training` → `src/train`. `data`, `utils`는 그대로 둠
- 이름 변경: `tests/src/`의 같은 폴더도 같은 이름으로 바꿈
- 이름 변경: `scripts/training/train.py` → `scripts/training/run_training.py`. 파일로 실행하면 스크립트 폴더가 `sys.path` 맨 앞에 들어가 `train` 패키지를 가림
- 갱신: [eval-inference-architecture](specs/evaluation/eval-inference-architecture.md) `0.0.0-draft.4` — 2절 이전 이름 대응, 3절 스크립트 이름 규칙
- 갱신: [training-architecture](specs/training/training-architecture.md) `0.3.0-draft.21`, [mlflow-tracking-spec](specs/tracking/mlflow-tracking-spec.md) `0.4.0-draft.10`, [inference-api-spec](plans/phase_2/inference/inference-api-spec.md) `0.0.0-draft.2`, [phase2-plan](plans/phase_2/roadmap/phase2-plan.md) `0.0.0-draft.2`, [overview](overview.md) `0.6.0-draft.16`, `README.md`
- 유지: ADR, 이전 날짜의 계획·보고 문서, 이 log의 이전 항목은 이전 이름을 씀
- 근거: 테스트 145개 통과. `src/`의 패키지 5개가 `/app/src`에서 찾아짐. 스크립트 모듈 12개 import, `run_training.py --cfg job` 실행 확인

## [2026-12-11] query | src 중복 함수 정리와 utils 패키지 추가

- 추가: `src/utils/files.py` — 파일 SHA-256, CSV 쓰기·읽기, JSONL 읽기. 프로젝트 패키지를 import하지 않는다
- 통합: 파일 해시 4벌(`data.validate`, `data.metadata`, `inference.models`, `training.provenance`) → `utils.files.sha256_file`. `provenance.file_sha256`은 감싸는 함수로 남김
- 통합: CSV 쓰기 8곳(복사된 함수 4개, 직접 쓰기 4곳), CSV·JSONL 읽기 7곳 → `utils.files`
- 통합: 크기 구간 상수·함수 3벌 → `data.metadata.size_bucket`. 촬영 묶음 정규식 3벌 → `data.child_zone.capture_group`(`strict` 인자)
- 통합: 메타데이터 `build.json` 검사 2벌 → `data.metadata.verify_metadata_inputs`. 확장 tag 8개 2벌 → `training.tracking.extended_tags`. CUDA 동기화 → `inference.models.sync_if_cuda`
- 갱신: [eval-inference-architecture](specs/evaluation/eval-inference-architecture.md) `0.0.0-draft.3` — 2절 모듈 표(`evaluation.session`, `utils.files`), 3절 실제 의존 그림, 의존 규칙, 한 곳에만 정의하는 것, 패키지 이름 가림 경고
- 갱신: [training-architecture](specs/training/training-architecture.md) `0.3.0-draft.20` — 4절 `src/` 트리, 5절 `extended_tags`, 6절 `training → utils`
- 근거: 테스트 145개 통과. ruff 신규 문제 없음(기존 I001 4건, TRY004 1건 유지)

## [2026-12-11] query | Phase 2 평가·추론 구현 및 기준 평가·오류 분석 보고

- 생성: [baseline-evaluation-report](records/experiments/baseline-evaluation-report.md), [error-analysis-strategy](plans/phase_2/evaluation/error-analysis-strategy.md) — 각 `0.0.0-draft.1`
- 갱신: [mlflow-tracking-spec](specs/tracking/mlflow-tracking-spec.md) `0.4.0-draft.9` — 7.3절 신규 학습 Run 확장 tag(09b) 반영
- 갱신: [eval-inference-architecture](specs/evaluation/eval-inference-architecture.md) `0.0.0-draft.2` — 구현 완료, `LibreDFINE` `eval()` 강제, `override_best_conf`·`invalid` Run 차단 반영
- 갱신: [index](index.md) `0.7.0-draft.19` — Phase 2 평가 결과 중분류 추가
- 실행 결과: 데이터 검증 100,279장(110 동일 바이트 중복 35그룹 발견), 메타데이터 100,279장/330,586객체(`raw_meta=used`), 9개 모델 `val`(`run-001`~`run-010`, `run-008` invalid, 회귀 5종 PASS) 및 최종 1회 `test`(`run-011`~`run-019`) 완료 및 MLflow 기록
- 주요 발견: `val` 1위는 `yolo9_p2-s.run-003.best`(AP50-95 `0.3448`), `test` 전체 AP50-95 1위는 `dfine-s.run-005.best`(`0.4484`, 110 강세), `test-101`·`AP50`·`AP_small`·`best_conf F1` 1위는 `yolo9_p2-s.run-003.best`(`0.4449`, F1 `0.7434`). `current_best`는 Orin Nano 측정 및 사용자 확정 전 `null` 유지

## [2026-12-11] ingest | 분할 계획 재배치

- 분할 계획 3개를 `configs/prep/splits/`로 옮겼다. `build_coco`에서 `splits@split_plan`으로 고른다.
- 갱신: [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md), [training-architecture](specs/training/training-architecture.md), [overview](overview.md)

## [2026-12-11] query | Phase 2 계획과 추론·평가 설계 문서

- 생성: [phase2-plan](plans/phase_2/roadmap/phase2-plan.md), [eval-inference-architecture](specs/evaluation/eval-inference-architecture.md), [inference-api-spec](plans/phase_2/inference/inference-api-spec.md), [evaluation-protocol](specs/evaluation/evaluation-protocol.md), [metadata-schema](specs/data/metadata-schema.md), [evaluation-spec](plans/phase_2/evaluation/evaluation-spec.md) — 모두 `0.0.0-draft.1`
- 갱신: [mlflow-tracking-spec](specs/tracking/mlflow-tracking-spec.md) `0.4.0-draft.8` — 7절 평가 Run(Experiment·이름, 필수 tag 값, 확장 tag 9개, Description, params, metrics, artifacts, 실패·무효 Run, 학습 Run 연결)
- 갱신: [baseline-spec](plans/phase_1/baseline/baseline-spec.md) `0.0.0-draft.4` — 1절 기준 모델 = `current_best` 대응, 4.1절 평가 방법을 Phase 2 평가 코드로, Phase 범위 1~2
- 갱신: [training-architecture](specs/training/training-architecture.md) `0.3.0-draft.18` — 4절 `scripts/` 폴더 구조(`data/`, `training/`), 11절 그림에 `session`과 과업별 폴더
- 갱신: [overview](overview.md) `0.6.0-draft.14` — 2절 Phase 2 상태와 승인 결정, 9절 읽는 순서
- 갱신: [index](index.md) `0.7.0-draft.18` — Phase 2 계획·설계·평가 기준 분류, 요구사항에 evaluation-spec
- 결정: 사용자가 Phase 2 결정 1A~7A를 승인했다(w8:pE 경유). 내용은 phase2-plan 2절
- 근거: LibreYOLO 1.8.0 동작(`lab`에서 확인: `predict` 인자, `boxes.xyxy` 원본 좌표, `boxes.xywh` 중심 좌표, 사전 학습 4종 COCO 80 class `person`=0, `rfdetr-s` 기본 입력 512, `speed` 빈 값), `detect-person-all-640` 메타데이터 값과 이미지당 GT 분포
- 미작성: `baseline-evaluation-report`, `error-analysis-strategy` (실행 뒤 w8:pE가 작성)

## [2026-12-11] query | 기준선 속도 목표 30 fps의 근거 확정

- 갱신: [baseline-spec](plans/phase_1/baseline/baseline-spec.md) `0.0.0-draft.3` — 4.2절 배포 조건(Orin Nano 1대당 카메라 1대, 카메라 30 fps), 학습 데이터 원본 fps(101 10 fps, 110 MP4 15 fps), 2.1절 `yolo9_p2-s` 속도 우선 확인, 6절 근거, 7절 출처 항목 완료
- 근거: 사용자 확인(2026-12-11)
- 미확정: 4.2절의 측정 세부 조건(기기 종류, 전원 모드, 정밀도, 입력 크기, 측정 범위)은 그대로 미정이다

## [2026-12-11] schema | Phase 2와 Phase 3 통합

- 규칙: Phase 2(추론, API)와 Phase 3(테스트, 평가)를 Phase 2(추론, test 평가, API)로 합친다. Phase 4(vision task 확장)는 Phase 3이 된다. 대분류는 `공통` + Phase 4개다
- 갱신: [docs/AGENTS.md](../AGENTS.md) — 대분류 수, Wiki 구조, 대분류 표
- 폴더: `phase_4/`를 지웠다(`.gitkeep`만 있었다). `phase_3/`은 vision task 확장 폴더로 쓴다
- 갱신: [index](index.md) `0.7.0-draft.17`, [overview](overview.md) `0.6.0-draft.13` — 2절 진행 단계, 4절 Phase 번호
- 갱신: [baseline-spec](plans/phase_1/baseline/baseline-spec.md) `0.0.0-draft.2`, [baseline-comparison-e50](records/experiments/baseline-comparison-e50.md) `0.0.0-draft.3`, [libreyolo-metrics](records/libreyolo/libreyolo-metrics.md) `0.0.0-draft.4`, [training-architecture](specs/training/training-architecture.md) `0.3.0-draft.16`, [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md) `0.3.0-draft.8`, [aihub-101-cctv](records/datasets/aihub-101-cctv.md) `0.1.1` — Phase 번호
- 유지: 승인된 [ADR-0008](specs/adr/adr-0008-resized-ssd-training-copy.md)의 "Phase 3 test 평가"는 고치지 않는다. 지금 번호로는 Phase 2다. 이 log의 이전 기록도 고치지 않는다

## [2026-12-11] query | 데이터 스크립트의 분할 안·출력 구성 로직을 src/data로 이동

- 갱신: [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md) `0.3.0-draft.7` — 4절 분할 안 생성 함수, 6.1절 `capture_plan`과 출처별 난수열, 6.4절 `reuse_locations` 유지 조건과 `dataset_layout`
- 이동: `scripts/data/build_coco.py`의 CSV 열·이미지 링크·이미지 루트 결정 → `data.build_coco.dataset_layout`
- 이동: `scripts/data/propose_splits.py`의 `capture_plan`, 분할 안 문서 조립, 기존 101 배정 재사용 검사 → `data.split_locations`(`capture_plan`, `location_plan`, `reuse_location_plan`)
- 유지: Hydra 설정 해석, 로그 설정, 파일 쓰기 호출, 결과 로그는 `scripts/`에 둔다([ADR-0002](specs/adr/adr-0002-scripts-by-output-stage.md))
- 근거: 테스트 121개 통과(단위 테스트 4개 추가). ruff 신규 문제 없음. 기존 I001 4건(`scripts/` import 순서)과 TRY004 1건은 그대로 둠

## [2026-12-11] query | 기준선 정의 초안

- 생성: [baseline-spec](plans/phase_1/baseline/baseline-spec.md) `0.0.0-draft.1` — 기준 모델 후보(`yolo9_p2-s`, `dfine-s`), 학습 조건(50 epoch, `best.pt`), test 평가 조건과 크기 분포, Orin Nano 30 fps 측정 조건, 합격 기준, 정해야 할 것
- 갱신: [baseline-comparison-e50](records/experiments/baseline-comparison-e50.md) `0.0.0-draft.2` — 7절에서 baseline-spec 링크
- 갱신: [overview](overview.md) `0.6.0-draft.12` — 1절 기준 모델 미정, 2절 Phase 1 상태, 7절 열린 질문
- 갱신: [index](index.md) `0.7.0-draft.16` — 공통 요구사항에 baseline-spec 추가
- 근거: `detect-person-all-640/annotations/test*.json` 상자 수(2026-12-11), `configs/train/train.yaml`, `configs/train/experiment/baseline.yaml`
- 미확정: 2~5절 값은 제안이다. 사용자 확인 전이다

## [2026-12-11] query | 학습 흐름을 training.session으로 이동 (2단계)

- 갱신: [training-architecture](specs/training/training-architecture.md) `0.3.0-draft.15` — 4절 폴더 구조, 5절 모듈 책임, 6절 의존성 규칙(`session`만 다른 training 모듈을 import), 7절 함수 호출 관계
- 이동: `run_new`·`run_resume`·`_run_attempt` → `src/training/session.py`. `scripts/train.py`는 Hydra 진입점만 남김. 테스트는 `tests/src/training/test_session.py`로 이동
- 수정: 1단계의 `provenance` → `rundir` import를 없앰. 모듈끼리 import하지 않는 규칙에 맞춤

## [2026-12-11] query | 학습 스크립트 재사용 함수를 src로 이동 (1단계)

- 갱신: [training-architecture](specs/training/training-architecture.md) `0.3.0-draft.14` — 4절 폴더 구조의 모듈 역할. `scripts/`는 실행 진입점, `src/`는 재사용 코드
- 이동: 실행 기록 함수 → `rundir`, 설정 읽기·비교 → `resume`, 학습 인자 → `runner`, 가중치 출처 run → `provenance`, SIGTERM·multiprocessing → `scripts/_common.py`
- 근거: 테스트 117개 통과, 스모크 `outputs/smoke/run-015` 1 epoch 완료

## [2026-12-11] query | 학습 실행 SIGTERM 처리와 검증·저장 간격 고정

- 갱신: [training-logging-plan](plans/phase_1/tracking/training-logging-plan.md) `0.0.0-draft.15` — `failed_stage`에 `setup` 추가, SIGTERM(`docker stop`)도 `interrupted`로 기록
- 갱신: [training-architecture](specs/training/training-architecture.md) `0.3.0-draft.13` — `train.yaml`에 `eval_interval: 10`, `save_period: 10` 추가
- 근거: `scripts/train.py`, `configs/train/train.yaml`, `tests/scripts/test_train.py`(107개 통과), `docker stop` 시험(`outputs/smoke/run-014`, 1초 만에 `interrupted`)

## [2026-12-11] query | 기준선 50 epoch 모델 비교

- 생성: [baseline-comparison-e50](records/experiments/baseline-comparison-e50.md) `0.0.0-draft.1` — 5개 모델(run-002~005, run-007) val 지표, 파라미터, GFLOPs, epoch 50 하락, val 크기 분포
- 갱신: [libreyolo-metrics](records/libreyolo/libreyolo-metrics.md) `0.0.0-draft.3` — 축소본 val 크기 분포(small 93.1%, large 5개)와 `mAP_large` 비교 제외
- 갱신: [libreyolo-models](records/libreyolo/libreyolo-models.md) `0.2.0-draft.3` — 기준선 학습을 마친 5개 모델과 비교 페이지 링크
- 갱신: [overview](overview.md) `0.6.0-draft.11` — Phase 1 상태, 기준선 50 epoch 결과 요약
- 갱신: [index](index.md) `0.7.0-draft.15` — Phase 1 "실험 결과" 중분류 추가
- 근거: `outputs/runs/detect/run-00{2,3,4,5,7}/`의 `run.json`·`status.json`·`train_config.yaml`·`metrics.jsonl`, MLflow `val/mAP50-95` 기록, `detect-person-all-640/annotations/val.json`
- 정리: 중단 run-001·run-006의 로컬 폴더와 MLflow Run을 지웠다(MLflow는 soft delete). run-001 수치는 [ADR-0008](specs/adr/adr-0008-resized-ssd-training-copy.md)에 남아 있다.

## [2026-12-10] lint | 최신 모델·DVC 반영과 문서 이해 보강

- 갱신: [libreyolo-models](records/libreyolo/libreyolo-models.md) `0.2.0-draft.2` — `rfdetr-s` 설정·의존성(`rfdetr-train`, `torch-hungarian`, `gcc`/`libc6-dev`)과 가중치 준비 열 추가
- 갱신: [training-architecture](specs/training/training-architecture.md) `0.3.0-draft.12` — 4절·11절의 `rfdetr-s` 설정과 C 컴파일러 반영, 9절 Hydra 설정 우선순위 추가
- 갱신: [dvc-tracking](specs/data/dvc-tracking.md) `0.0.0-draft.10` — `detect-person-all-640` 포인터 2개(`8ed478d6be04`)와 추적 여부 기준 표 추가, 미추적 가중치에 `LibreRFDETRs.pt` 추가
- 갱신: [libreyolo-metrics](records/libreyolo/libreyolo-metrics.md) `0.0.0-draft.2` — 640 축소 복사본의 `mAP_small`·`medium`·`large` 크기 구간 주의, YOLOX 외 계열 손실·학습률 차이 안내 추가
- 갱신: [overview](overview.md) `0.6.0-draft.10` — 기준일 `2026-12-10`, 진행 사항, 가공 데이터셋 비교 표(4.3절), `rfdetr-s` 모델과 `detect-person-all-640` 학습 예시, 용어 추가
- 갱신: [index](index.md) `0.7.0-draft.14` — 갱신 페이지 요약 반영과 `mlflow-tracking-spec` 초안 판본 오차(`draft.5` → `draft.7`) 수정
- 근거: `configs/train/model/rfdetr-s.yaml`, `pyproject.toml`, `docker/Dockerfile`, `data/processed/detect-person-all-640.dvc`, `configs/data/detect-person-all-640.yaml.dvc`, `data/processed/detect-person-all-640/metadata.yaml`

## [2026-12-09] query | 학습 이미지 경로 HDD·SSD 반영

- 생성: [ADR-0008](specs/adr/adr-0008-resized-ssd-training-copy.md) `0.1.0` — 학습용 640 축소 복사본을 SSD에 둔다. 2026-12-07 사용자 결정
- 갱신: [training-architecture](specs/training/training-architecture.md) `0.3.0-draft.11` — 8절 데이터 흐름 다이어그램과 이미지 경로 표
  - 이미지 경로 3가지: HDD 원본, 원본+110 추출 프레임, SSD 축소 복사본
  - `checks`는 축소본으로 학습해도 `data/raw/` 링크 대상을 확인한다.
- 갱신: [overview](overview.md) `0.6.0-draft.9` — 3절 전체 흐름(7단계), 1절, 4.3절, 5.3절, 6절. 7절의 HDD·SSD 열린 질문 삭제
- 갱신: [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md) `0.3.0-draft.6` — 5.4절, 7절 체크 항목, 8절
- 갱신: [ADR-0001](specs/adr/adr-0001-coco-json-labels.md) `0.1.1` — 관련 절에 ADR-0008 링크만 추가
- 갱신: [index](index.md)
- 근거: `configs/data/*.yaml`의 이미지 루트, `lsblk`, `detect-person-all-640/metadata.yaml`, `run-001`·`run-002`의 `metrics.jsonl`

## [2026-12-09] query | 학습 구조 아키텍처 다이어그램 갱신

- 갱신: [training-architecture](specs/training/training-architecture.md) `0.3.0-draft.10` — 11절 다이어그램, 3절 전처리 행, 4절 `train` 의존성
  - 실행 층에 `_common`, `extract_child_frames`, `resize_dataset`을 추가했다.
  - LibreYOLO에 학습 가능 모델 계열을 적었다. 외부 저장소에 `weights/`를 추가했다.
  - `train` 그룹에 `rfdetr-train`과 `torch-hungarian`을 적었다.
- 근거: `scripts/`, `src/`의 import, `configs/train/model/`, `pyproject.toml`

## [2026-12-08] query | yolo9_p2-s 가중치 옮겨 받기

- 갱신: [libreyolo-models](records/libreyolo/libreyolo-models.md) `0.2.0-draft.1` — 설정 모델 표, "yolo9_p2-s 가중치 옮겨 받기" 절
  - `LibreYOLO9P2s.pt`는 공개 가중치가 아니다(HTTP 401). VisDrone 미리보기는 비상업 라이선스라 쓰지 않는다.
  - yolo9-s COCO 가중치를 옮겨 받는다. P2 검출 층만 새로 학습한다.
  - 스모크: 텐서 1,332개 옮김, 6개 건너뜀. val mAP50-95 0.0723(`outputs/smoke/run-007`).
- 갱신: [training-architecture](specs/training/training-architecture.md) `0.3.0-draft.8` — 모델 설정의 `model_class`, `size`
- 갱신: [dvc-tracking](specs/data/dvc-tracking.md) `0.0.0-draft.8` — `weights/LibreYOLO9s.pt` 추적 추가
- 갱신: [index](index.md)
- 근거: `lab` 이미지의 LibreYOLO 1.8.0 소스(`models/yolo9_p2/model.py`, `models/yolo9/model.py`), `outputs/smoke/run-006`·`run-007`

## [2026-12-07] query | LibreYOLO 학습 지표 설명

- 생성: [libreyolo-metrics](records/libreyolo/libreyolo-metrics.md) `0.0.0-draft.1`
  - 기록 위치별 이름, 손실 성분, COCO mAP·AR, `best_conf`, 검증 속도, 학습률과 진행 상태를 적었다.
  - `metrics/precision`은 `mAP50-95`, `metrics/recall`은 `AR100`의 별칭이다.
  - `l1` 손실은 증강을 끈 마지막 15 에폭에서만 쓴다. `outputs/smoke/run-004` 증강 에폭에서 0이었다.
- 갱신: [mlflow-tracking-spec](specs/tracking/mlflow-tracking-spec.md) `0.4.0-draft.6` 5.1절, [overview](overview.md) `0.6.0-draft.8` 5.3절, [index](index.md)
- 근거: `lab` 이미지의 LibreYOLO 1.8.0 소스, `outputs/smoke/run-003`·`run-004`의 `metrics.jsonl`

## [2026-12-07] query | detect-person-all DVC 등록과 폴더 링크 처리

- `lab`에서 `detect-person-all`, `aihub110-frames`, `detect-person-all.yaml`을 `dvc add`로 등록했다.
- DVC 3.67.1은 `images/`의 폴더 링크를 따라가지 않는다. 원본은 해시하지 않는다. 복원하면 링크가 없다.
- 갱신: [dvc-tracking](specs/data/dvc-tracking.md) `0.0.0-draft.7` — 추적 대상 3개, 1.1절 폴더 링크 처리, `dataset_hash`
- 갱신: [ADR-0007](specs/adr/adr-0007-video-frames-image-root.md) `0.0.0-draft.2` — 결과의 DVC 위험을 확인 결과로 바꿨다
- 갱신: [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md) `0.3.0-draft.4` 9절, [overview](overview.md) `0.6.0-draft.7` 7절, [index](index.md)

## [2026-12-07] query | detect-person-all 구성과 110 MP4 프레임 복구

- 생성: [ADR-0007](specs/adr/adr-0007-video-frames-image-root.md) `0.0.0-draft.1` — 110 MP4 프레임 추출과 이미지 루트 링크 (제안)
- 갱신: [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md) `0.3.0-draft.3`
  - 4.4절에 배정 도구 비교를 적었다. 지역 탐색을 유지한다. sklearn 분할은 쓰지 않는다.
  - 6절에 110 촬영 묶음 분할, K=38 샘플링, MP4 프레임 복구, `detect-person-all` 구성을 적었다.
  - 110 배경 부족과 101 val·test의 Bbox 수 차이를 적었다.
- 갱신: [aihub-110-child-zone](records/datasets/aihub-110-child-zone.md) `0.2.0-draft.1` — 7절 MP4 프레임 대응과 확인 방법
- 갱신: [raw-manifest](specs/data/raw-manifest.md) `0.2.0-draft.1` — 110 재생성 결과, `video_frame`, `ambiguous_video`, 남은 불일치 분류
- 갱신: [dvc-tracking](specs/data/dvc-tracking.md) `0.0.0-draft.6` — 합친 데이터셋 미추적, `images/` 링크 확인 필요
- 갱신: [training-architecture](specs/training/training-architecture.md) `0.3.0-draft.7` — 9절 `hydra.searchpath` 제거와 `common.yaml` 링크, 8절 이미지 루트
- 갱신: [overview](overview.md) `0.6.0-draft.6` — 2절, 4절, 6~8절, [index](index.md)
- 근거: `data/processed/detect-person-all/metadata.yaml`, `data/interim/aihub110-frame-check/`

## [2026-12-07] query | 스모크·기준선 실행 기록과 시스템 지표

- 갱신: [training-naming-plan](plans/phase_1/tracking/training-naming-plan.md) `0.0.0-draft.4`
  - 현재 조회 예시를 앞에 두었다.
  - 스모크 `outputs/smoke/run-001`의 `run.json`은 `completed`, `mlflow_run_id=null`이다.
  - 2026-12-06의 `outputs/verification/naming-v2`, `person` Experiment, Run ID, 수치는 당시 검증 기록으로 보존했다.
- 갱신: [mlflow-tracking-spec](specs/tracking/mlflow-tracking-spec.md) `0.4.0-draft.5`
  - 스모크와 기준선의 데이터, 에폭, 결과 루트, 기본 추적을 적었다.
  - 표시 이름이 같은 Run은 `purpose`, `run_dir`, MLflow Run ID로 구분한다.
  - 5.1절에 시스템 지표 기본값을 적었다. 에폭별 학습 지표와 구분했다.
- 갱신: [training-logging-design](specs/training/training-logging-design.md) `0.3.0-draft.1` — 결과 폴더 그림, 2026-12-07 호환성 표
- 갱신: [training-architecture](specs/training/training-architecture.md) `0.3.0-draft.6` — 디렉터리 그림, `tracking/mlflow.yaml`, 결정 사항
- 갱신: [overview](overview.md) 5.1절, [libreyolo-mlflow](records/libreyolo/libreyolo-mlflow.md)의 ADR-0006 참조, [index](index.md)
- 근거: `configs/train/`, `outputs/smoke/run-001/`, `lab` 이미지의 MLflow 3.18.0 소스

## [2026-12-07] query | 신규 스모크 실행 경로 분리

- 스모크 로그와 체크포인트를 `outputs/smoke/` 아래에 기록한다. MLflow를 켠 실행은 `person-detection`에서 `purpose`와 `run_dir`로 찾는다. [MLflow 기록 규격](specs/tracking/mlflow-tracking-spec.md#4-run-이름-규칙)

## [2026-12-07] query | 보행자 탐지 MLflow Experiment 이름

- 신규 학습의 Experiment를 `person`에서 `person-detection`으로 변경했다. 모델과 데이터 출처는 태그로 구분한다. [ADR-0006](specs/adr/adr-0006-mlflow-experiment-names.md)
- 기존 실행은 원래 Experiment에서 조회하고 재개한다. [MLflow 기록 규격](specs/tracking/mlflow-tracking-spec.md#3-experiment-이름-규칙)

## [2026-12-07] query | 스모크 학습의 기본 추적 설정

- 일반 스모크는 로컬에만 기록한다. MLflow 연동을 점검할 때는 `tracking=mlflow`를 지정한다. [MLflow 기록 규격](specs/tracking/mlflow-tracking-spec.md#1-적용-범위)

## [2026-12-07] query | 가공 데이터셋 폴더와 학습 입력 이름 일치

- 기준 데이터셋은 `person`, smoke는 `person-mini`를 사용한다. [ADR-0005](specs/adr/adr-0005-processed-dataset-names.md)
- `person`과 `aihub101-ped`의 데이터·YAML 포인터 4개를 갱신했다. `lab`에서 DVC 상태와 분할별 이미지·상자 수를 확인했다. [DVC 추적 대상](specs/data/dvc-tracking.md#1-추적-대상)
- MLflow 기록 규격 초안에 현재 데이터셋 이름과 해시 예시를 반영했다. [필수 태그](specs/tracking/mlflow-tracking-spec.md#52-필수-tags)

## [2026-12-06] query | 학습 출력과 MLflow 조회 예시

- 스모크 실행 `run-001`의 설정, 가중치, 에폭 지표를 대조했다. [실제 실행 기록 확인](plans/phase_1/tracking/training-naming-plan.md#실제-실행-기록-확인)
- [학습 사용법](../../README.md#학습)과 [목차](index.md)에서 예시를 연결했다.

## [2026-12-06] query | 학습 기록 2차 규격 발행

- [학습 실행 기록 설계](specs/training/training-logging-design.md)를 `0.2.0`으로 발행했다.
- [MLflow 실험 기록 규격](specs/tracking/mlflow-tracking-spec.md)을 `0.3.0`으로 발행했다.
- 발행 근거는 2차 검증 기준 11개의 결과다. [검증 결과](specs/training/training-logging-design.md#2차-검증-결과)

## [2026-12-06] query | 학습 이름 규칙과 데이터 출처 태그 2차 구현

- [2차 구현과 검증](plans/phase_1/tracking/training-naming-plan.md)에 작업 순서와 검증 절차를 추가했다.
- [학습 기록 설계](specs/training/training-logging-design.md#2차-검증-결과)에 결과를 기록했다.
- [MLflow 규격](specs/tracking/mlflow-tracking-spec.md)과 [학습 구조](specs/training/training-architecture.md)에 실행명과 태그를 반영했다.
- [데이터 분할 계획](plans/phase_0/data/dataset-split-plan.md)과 [DVC 추적 대상](specs/data/dvc-tracking.md)에 새 기준 데이터를 반영했다.
- [프로젝트 개요](overview.md), [목차](index.md), [사용 안내](../../README.md)의 학습 예시를 갱신했다.

## [2026-12-06] lint | 이름 규칙 2차 반영 점검

- 갱신: [training-logging-design](specs/training/training-logging-design.md) `0.2.0-draft.2`
  - 1차 검증 기준 두 행을 1차 규칙(`-vN`)으로 되돌렸다. W9가 검증한 규칙이다.
  - 2차 구현 범위와 2차 검증 기준 11개를 더했다.
- 갱신: [training-logging-plan](plans/phase_1/tracking/training-logging-plan.md)에 1차 예시라는 안내를 넣었다.
- 갱신: [dvc-tracking](specs/data/dvc-tracking.md) 4절에 `dataset_hash` 태그를 적었다.
- 갱신: [overview](overview.md)의 진행 단계, 열린 질문, 용어, 읽는 순서
- 갱신: `README.md`의 `build_coco.py` 예시를 `name=person-v3`로 바꿨다.
- 갱신: [index](index.md)
- 과거 실행 결과와 작업 기록의 이전 이름은 고치지 않았다.

## [2026-12-06] query | 실행·데이터셋 짧은 이름과 출처 태그

- 생성: [ADR-0004](specs/adr/adr-0004-short-run-dataset-names.md). [ADR-0003](specs/adr/adr-0003-training-run-naming.md)을 대체됨으로 바꿨다.
- 갱신: [mlflow-tracking-spec](specs/tracking/mlflow-tracking-spec.md) `0.3.0-draft.1`, [training-logging-design](specs/training/training-logging-design.md) `0.2.0-draft.1`, [training-architecture](specs/training/training-architecture.md) `0.3.0-draft.1`
- 갱신: [libreyolo-mlflow](records/libreyolo/libreyolo-mlflow.md), [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md), [overview](overview.md), [index](index.md)
- 데이터셋 이름은 `person-v<번호>`다. 새 이름은 `v3`부터 쓴다.
- 기본 실행 폴더는 `run-<번호 3자리>`다. 사용자 지정 이름이 겹치면 `_2`를 붙인다.
- experiment 이름은 `person`이다. 프로젝트 단계 `phase1`을 뺐다.
- 태그 `dataset_source`(원본 폴더 이름), `dataset_hash`(DVC md5 앞 12자리)를 더했다.
- 근거: MLflow Dataset Tracking, W&B Artifacts 문서. 이름 대신 기록으로 데이터셋을 식별한다.
- 코드는 아직 바꾸지 않았다.

## [2026-12-05] query | 학습 실행 기록 1차 규격 발행

- [학습 실행 기록 설계](specs/training/training-logging-design.md)를 `0.1.0`으로 발행했다.
- [MLflow 기록 규격](specs/tracking/mlflow-tracking-spec.md)과 [학습 구조](specs/training/training-architecture.md)를 `0.2.0`으로 올렸다.
- [overview](overview.md)와 [index](index.md)에 결과 경로와 문서 상태를 반영했다.
- 신규 학습은 작업별 폴더를 확보한다. 재개는 기존 MLflow Run에 이어 쓴다.
- [W9 결과](plans/phase_1/tracking/training-logging-plan.md#54-실행-결과-2026-12-05)에 따라 최초 설정의 학습 시작 시점 업로드를 명시했다.
- [구현 계획](plans/phase_1/tracking/training-logging-plan.md)에 W10 완료를 기록했다.

## [2026-12-05] query | 학습 실행 기록 1차 구현 계획

- 생성: [training-logging-plan](plans/phase_1/tracking/training-logging-plan.md)
  - 설계 draft.12의 1차 구현을 작업 단위 W1~W10으로 나눴다.
  - 단위마다 바꿀 파일, 작업 목록, 단위 테스트, 완료 조건을 적었다.
  - 설계 검증 기준 22개를 단위·스모크·관찰로 나누고 명령을 적었다.
  - `run.json` 예시, 미결 사항 3개, 진행 현황 표를 넣었다.
- 갱신: [학습 기록 설계](specs/training/training-logging-design.md)를 `0.1.0-draft.12`로 올렸다.
  - 재개 인자 복원 설명을 고쳤다. YOLOX 등 `RESUME_RESTORES_TRAIN_ARGS` 계열은 호출에 없는 인자를 체크포인트에서 복원한다.
  - 근거: LibreYOLO 1.8.0 `models/base/model.py`의 `_resume_train_args`.
  - 결론인 "`config.yaml`로 최초 인자를 다시 전달한다"는 같다.
  - 구현 순서 절에 구현 계획 링크를 넣었다.
- 갱신: [index](index.md)

## [2026-12-05] query | 신규 학습 서버 확인과 재개 거부 후 대안

- 갱신: [학습 기록 설계](specs/training/training-logging-design.md)를 `0.1.0-draft.11`로 올렸다.
  - `tracking=mlflow` 신규 학습은 폴더 확보 전에 `/health`를 확인한다. 5초, 재시도 없음.
  - 확인에 실패하면 폴더를 만들지 않고 종료한다. 서버 시작과 `tracking=none`을 안내한다.
  - 재개 전 검사 6개를 정했다. 검사에서 걸리면 거부하고 폴더 파일을 바꾸지 않는다.
  - 검사 통과 후 LibreYOLO가 체크포인트를 읽지 못하면 실패로 기록한다.
  - 재개를 거부하면 새 학습과 `model.weights=<폴더>/weights/last.pt` 새 학습을 안내한다.
  - 근거: MLflow 3.18.0 `environment_variables.py`, `server/__init__.py`, LibreYOLO 1.8.0 `loggers/base.py`, `models/yolox/model.py`.

## [2026-12-05] lint | 재개 MLflow 동작과 버전 정리

- 갱신: [학습 기록 설계](specs/training/training-logging-design.md)를 `0.1.0-draft.10`으로 올렸다.
  - 재개 시 로거 동작을 정했다. 기존 Run을 열고 파라미터와 설정 파일은 다시 기록하지 않는다.
  - 저장된 MLflow Run을 조회할 수 없으면 재개를 거부한다.
  - 아티팩트 경로를 현행 최상위로 되돌렸다.
  - 재개 명령을 `resume=<실행 폴더 경로>`로 정했다. 학습기 인자는 `config.yaml`로 다시 만든다.
  - 결과는 선택한 폴더에 이어 쓴다. `run_dir`과 다른 폴더는 재개할 수 없다.
  - `project: outputs/runs/${task}`와 호환성 기준 절을 추가했다. 제목에서 전처리를 뺐다.
  - 근거: `lab` 이미지의 LibreYOLO 1.8.0 소스(`trainer.py`, `artifacts.py`, `mlflow_logger.py`).
- 갱신: 4절에 후속 범위를 반영했다. 검토본은 `0.0.0-draft.2`다. [dvc-tracking](specs/data/dvc-tracking.md)
- 수정: 결과 경로에 ADR-0003 구현 전 표시, `exist_ok` 설명, 12절 결정. [학습 구조](specs/training/training-architecture.md)
- 수정: 5.2절 경로 표시와 6절 ADR-0003 행. [overview](overview.md)
- 갱신: [index](index.md)

## [2026-12-05] schema | 시작 버전과 판본 갱신 규칙 정리

- 갱신: [문서 작성 지침](../AGENTS.md)과 [설계](.templates/design-spec-template.md)·[ADR 템플릿](.templates/adr-template.md)
- 새 문서는 `0.0.0`, 새 초안은 `0.0.0-draft.1`을 시작값으로 쓴다.
- 첫 승인판은 `0.1.0`으로 발행한다.
- 버전이 있는 문서는 변경 유형에 따라 현재 판본을 올린다.

## [2026-12-05] query | 학습 기록 1차 범위와 실행명 확정

- 갱신: [학습 기록 설계](specs/training/training-logging-design.md)를 `0.1.0-draft.9`로 올렸다.
- 로컬 실행 기록, 로그 분리, 같은 MLflow Run으로 재개를 명시했다.
- 스윕은 남은 작업을 실행한 뒤 일부 실패 시 코드 `1`로 종료한다.
- 생성: [ADR-0003](specs/adr/adr-0003-training-run-naming.md)에 실행 폴더 명명 결정을 기록했다.
- 갱신: [index](index.md)

## [2026-12-05] query | 학습 로그 보존과 재개 설정 검토 반영

- 갱신: [학습 기록 설계](specs/training/training-logging-design.md)를 `0.1.0-draft.8`로 올렸다.
- 초기화 전 로그 보존과 로그 통합 조건을 명시했다.
- 재개 시 기존 설정을 복원하고 목표 에폭 변경은 보류했다.

## [2026-12-05] lint | 낡은 설명 정리와 DVC 페이지 추가

- 생성: [dvc-tracking](specs/data/dvc-tracking.md)
- 수정: callback tag 방식 경고, 1.8.0 artifact 차이, 조사 당시 예시 표시. [MLflow 연동](records/libreyolo/libreyolo-mlflow.md)
- 수정: 4절 추가 파일 설명과 `train` 그룹 의존성. [학습 구조](specs/training/training-architecture.md)
- 수정: 가중치 DVC 추적, 결과 경로의 "임시" 표현, `v1` val 장소 설명. [분할 계획](plans/phase_0/data/dataset-split-plan.md)
- 수정: PyPI 확인일. [LibreYOLO 모델](records/libreyolo/libreyolo-models.md)
- 추가: 2026-12-04의 누락 기록 3건을 소급했다.
- 갱신: [index](index.md), [overview](overview.md)

## [2026-12-05] query | run 이름 규칙과 smoke-mini 기록 정리

- 결정: `smoke-mini`는 MLflow에 올리지 않는다. 결과 폴더가 없다. [MLflow 연동](records/libreyolo/libreyolo-mlflow.md)
- 갱신: [학습 기록 설계](specs/training/training-logging-design.md)를 `0.1.0-draft.7`로 올렸다. 폴더 안에서 모델과 데이터셋을 찾는 위치를 적었다.
- 갱신: [분할 계획](plans/phase_0/data/dataset-split-plan.md) 8.2절, [overview](overview.md) 5.3절에 `yolox-s_aihub101-ped-mini` 결과를 넣었다.

## [2026-12-05] lint | 전체 요약 재작성과 코드 대조

- 갱신: [overview](overview.md)를 전체 요약으로 다시 썼다. 흐름도, 단계별 상태, 용어, 읽는 순서를 넣었다.
- 수정: [학습 구조](specs/training/training-architecture.md) 9절·10.2절을 현재 설정과 `compose.yaml`에 맞췄다.
- 수정: `purpose` tag 값을 `manual`, `smoke`, `baseline`으로 고쳤다. [MLflow 기록 규격](specs/tracking/mlflow-tracking-spec.md)
- 수정: 없어진 커밋 해시를 고쳤다. [ADR-0002](specs/adr/adr-0002-scripts-by-output-stage.md), [학습 구조](specs/training/training-architecture.md) 12절
- 수정: 데이터셋 YAML의 DVC 추적, 낡은 설치 상태와 경고 설명. [분할 계획](plans/phase_0/data/dataset-split-plan.md), [MLflow 연동](records/libreyolo/libreyolo-mlflow.md)
- 수정: 깨진 템플릿 링크와 callout 경계. [데이터셋 형식](records/libreyolo/libreyolo-dataset-formats.md)

## [2026-12-04] schema | 문서 시작 버전을 0.0.0으로 변경 (소급 기록)

- 갱신: 시작 버전을 기존 문서 `0.0.0`, 새 초안 `0.0.0-draft.1`로 바꿨다. [문서 작성 지침](../AGENTS.md)

## [2026-12-04] query | 학습 결과 폴더 명명 규칙 (소급 기록)

- 갱신: [학습 기록 설계](specs/training/training-logging-design.md)에 `outputs/runs/<task>/<실행명>/` 규칙을 넣었다. [학습 구조](specs/training/training-architecture.md), [index](index.md)

## [2026-12-04] schema | 템플릿 위치 이동과 버전 규칙 정리 (소급 기록)

- 이동: `wiki/.templates/`를 `docs/.templates/`로 옮겼다. [ADR 템플릿](.templates/adr-template.md), [설계 규격 템플릿](.templates/design-spec-template.md)
- 갱신: [문서 작성 지침](../AGENTS.md)의 버전 규칙

## [2026-12-04] query | 학습 기록 설계 검토 반영

- 갱신: [학습 기록 설계](specs/training/training-logging-design.md)를 `0.1.0-draft.6`으로 올렸다.
- 시도 상태, 재개 설정과 출처, MLflow 아티팩트 범위를 정리했다.
- DVC 입력 일치와 원격 복원 검증을 추가했다.

## [2026-12-04] schema | 문서 전체에 SemVer 적용

- 기존 문서에 버전 관리 기준선을 표시했다. 초안과 템플릿에는 초안 버전을 적용했다. [문서 작성 지침](../AGENTS.md)

## [2026-12-04] query | 실행 기록 설계 문서 버전 표기

- 생성: [설계 규격 템플릿](.templates/design-spec-template.md)에 SemVer 기준을 정했다.
- 갱신: [실행 기록 설계](specs/training/training-logging-design.md)의 첫 초안을 `0.1.0-draft.1`로 표시했다.

## [2026-12-04] query | 실행 기록 설계 1차 초안

- 생성: [실행 기록 설계 1차 초안](specs/training/training-logging-design.md)
- 갱신: [학습 구조](specs/training/training-architecture.md), [목차](index.md)

## [2026-12-04] query | 현재 학습 실행의 기록 형식

- 갱신: [학습 구조](specs/training/training-architecture.md#현재-학습-실행의-기록-형식)

## [2026-12-04] query | Hydra와 MLflow의 기본 파일 생성 규칙

- 갱신: [학습 구조](specs/training/training-architecture.md#hydra-실행-기록), [MLflow 기록 규격](specs/tracking/mlflow-tracking-spec.md#mlflow-서버-기본값)

## [2026-12-04] query | Hydra 단일 실행 경로 전환 계획

- 갱신: [학습 구조](specs/training/training-architecture.md#hydra-실행-기록)

## [2026-12-04] lint | Hydra와 MLflow 공식 문서 대조

- 갱신: [학습 구조](specs/training/training-architecture.md), [MLflow 기록 규격](specs/tracking/mlflow-tracking-spec.md)

## [2026-12-04] lint | Hydra 설정 기록과 MLflow 저장 규격

- 갱신: [MLflow 기록 규격](specs/tracking/mlflow-tracking-spec.md), [학습 구조](specs/training/training-architecture.md), [프로젝트 작업 지침](../../AGENTS.md)

## [2026-11-30] query | Phase 1 검증 패키지(`faster-coco-eval`)와 후보 모델 설정 추가
- 변경: `pyproject.toml`에 `libreyolo[fast-eval,mlflow]==1.8.0` 적용, `configs/train/model/`에 후보 모델 5개(`yolox-m`, `yolo9-t`, `yolo9-s`, `yolo9_p2-s`, `dfine-s`) 추가, `src/training/runner.py` 가중치 자동 다운로드 허용.
- 갱신: [libreyolo-models](records/libreyolo/libreyolo-models.md)

## [2026-11-29] query | Phase 1 설계 확정과 MLflow 기록 규격 작성
- 결정: run 이름 `<모델>_<데이터셋>`(-vN), 첫 기준 모델 `yolox-s`, 공통 설정 `configs/common.yaml` 공유, `git_dirty=true` 시 학습 허용·tag 기록.
- 생성: [mlflow-tracking-spec](specs/tracking/mlflow-tracking-spec.md)
- 갱신: [training-architecture](specs/training/training-architecture.md), [libreyolo-mlflow](records/libreyolo/libreyolo-mlflow.md), [overview](overview.md), [index](index.md)

## [2026-11-29] lint | `v2` 분할과 `smoke-v2` 결과 반영
- 근거: `configs/data/aihub101-ped-v2.splits.yaml`, `data/processed/aihub101-ped-v2/metadata.yaml`, `outputs/runs/smoke-v2/`.
- 추가: `v2` 배정 표(4.1절, 4.2절), 전체 `v2` 생성·1 epoch HDD 속도 검증 결과(8.4절).
- 갱신: [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md), [overview](overview.md), [index](index.md)

## [2026-11-27] query | MLflow experiment 이름과 tag
- 근거: MLflow 공식 문서, Databricks 문서, 실험 관리 가이드.
- 결정: experiment 이름 `<과제>/<데이터셋>/<단계>`. tag에 `git_branch`, `model` 추가.
- 갱신: [training-architecture](specs/training/training-architecture.md) (5절, 7절, 9절, 10.3절 신설, 12절), [libreyolo-mlflow](records/libreyolo/libreyolo-mlflow.md) (6절)

## [2026-11-27] query | MLflow 시험 결과 반영
- 근거: mini 1 epoch 시험(2026-11-26). 문제 5개와 해결 방법.
- 갱신: [training-architecture](specs/training/training-architecture.md) (1.2절 N7·N8, 3~5절, 7절, 9절, 10.1절·10.2절 신설, 12절), [libreyolo-mlflow](records/libreyolo/libreyolo-mlflow.md) (6절 저장소·artifact 결정)

## [2026-11-26] query | Phase 1 학습 구조 설계
- 생성: [training-architecture](specs/training/training-architecture.md)
- 갱신: [index](index.md) (Phase 1 > 설계)

## [2026-11-26] schema | 결정 기록(ADR) 도입
- 근거: 이웃 프로젝트(project-HNU-2026_residual-pedestrian)의 ADR 규칙과 템플릿을 옮겼다.
- 생성: `docs/adr/`, `wiki/.templates/adr-template.md`, [adr-0001-coco-json-labels](specs/adr/adr-0001-coco-json-labels.md), [adr-0002-scripts-by-output-stage](specs/adr/adr-0002-scripts-by-output-stage.md)
- 갱신: `docs/AGENTS.md` (층 구성 표, frontmatter `adr`, "결정 기록 (ADR)" 절), [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md) (5.3절, 5.4절 링크), [index](index.md) (Phase 0 > 결정)

## [2026-11-26] schema | Phase 0 실행 스크립트 분리
- 근거: `src/data/`의 실행 로직을 `scripts/`로 옮겼다. 같은 이름의 데이터셋은 버전을 올린다.
- 갱신: [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md), [raw-manifest](specs/data/raw-manifest.md)

## [2026-11-24] schema | Phase 폴더로 위키 재구성
- 규칙: 최상위 폴더를 `phase_0`~`phase_4`로 나눈다. 종류 폴더는 Phase 폴더 안에 둔다.
- 규칙: `index.md` 대분류를 `공통`, `Phase 0`~`Phase 4`로 바꾼다.
- 이동: Phase 0에 데이터셋 3개, raw-manifest, dataset-split-plan, libreyolo-dataset-formats.
- 이동: Phase 1에 libreyolo-models, libreyolo-mlflow, libreyolo-model-reference.
- 수정: 모든 상대 링크와 frontmatter `sources` 경로.
- 갱신: `docs/AGENTS.md`, [index](index.md)

## [2026-11-24] query | 장소별 배정 목록과 수
- 근거: `configs/data/aihub101-ped-v1.splits.yaml`, `data/interim/raw-manifests/101/manifest.csv`.
- 추가: 장소별 카메라 수, 이미지 수, 배정 안에서 확인한 점.
- 갱신: [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md), [index](index.md)

## [2026-11-24] lint | 문서 전체 일치 점검
- 수정: README 폴더 구조에 `docs/`, `outputs/`를 넣고 `weights/` 위치를 바로잡았다.
- 추가: AGENTS.md와 분할 계획 7절에 학습 결과 경로 `outputs/`.
- 갱신: [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md)

## [2026-11-24] lint | 진행 상황 갱신
- 수정: 학습 결과 경로 `data/interim/runs` → `outputs/runs`.
- 갱신: [overview](overview.md), [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md)

## [2026-11-24] query | LibreYOLO MLflow 지원 여부
- 근거: 설치된 `libreyolo==1.8.0` 코드, [Experiment loggers](https://www.libreyolo.com/docs/train/loggers).
- 생성: [libreyolo-mlflow](records/libreyolo/libreyolo-mlflow.md)
- 갱신: [libreyolo-model-reference](records/libreyolo/libreyolo-model-reference.md), [libreyolo-models](records/libreyolo/libreyolo-models.md), [index](index.md)

## [2026-11-24] lint | 공식 문서 대조와 미확인 주장 점검
- 근거: [형식 문서](https://www.libreyolo.com/docs/reference/dataset-formats), [학습 데이터셋 문서](https://www.libreyolo.com/docs/train/datasets), `data/raw/`의 101 JSON과 110 파일.
- 갱신: [libreyolo-dataset-formats](records/libreyolo/libreyolo-dataset-formats.md), [aihub-101-cctv](records/datasets/aihub-101-cctv.md), [aihub-110-child-zone](records/datasets/aihub-110-child-zone.md)

## [2026-11-24] lint | 결정 사항과 mini 검증 결과 반영
- 근거: `configs/data/aihub101-ped-v1.splits.yaml`, `data/processed/aihub101-ped-mini/metadata.yaml`, `data/interim/runs/smoke-mini/`.
- 결정: 장소 단위 분할, 클래스 `person` 1개, 결과 경로 `data/processed/`.
- 수정: 해결된 미정 항목, 낡은 "학습 실행 안 함" 표현, `raw-manifest` frontmatter의 `sources` 형식.
- 갱신: [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md), [libreyolo-models](records/libreyolo/libreyolo-models.md), [libreyolo-dataset-formats](records/libreyolo/libreyolo-dataset-formats.md), [raw-manifest](specs/data/raw-manifest.md), [aihub-101-cctv](records/datasets/aihub-101-cctv.md), [aihub-110-child-zone](records/datasets/aihub-110-child-zone.md), [overview](overview.md), [index](index.md)

## [2026-11-24] lint | 이미지 복사 없이 원본 경로 사용
- 근거: LibreYOLO는 YAML 루트와 COCO `file_name`을 이어서 이미지를 읽는다.
- 갱신: [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md)

## [2026-11-24] query | 원본 manifest 생성 결과
- 근거: `data/interim/raw-manifests/`의 CSV 3개를 집계했다.
- 생성: [raw-manifest](specs/data/raw-manifest.md)
- 갱신: [index](index.md), [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md)

## [2026-11-21] lint | manifest 이미지 경로 예시 수정
- 갱신: [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md)

## [2026-11-21] lint | 데이터셋 계획과 실행 환경 정리
- 갱신: [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md), [libreyolo-models](records/libreyolo/libreyolo-models.md)

## [2026-11-21] query | manifest.csv 구성 확정
- 결정: COCO JSON과 별도 CSV로 둔다.
- 갱신: [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md)

## [2026-11-21] query | 라벨 형식을 COCO JSON으로 변경
- 갱신: [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md), [aihub-101-cctv](records/datasets/aihub-101-cctv.md), [index](index.md)

## [2026-11-21] query | LibreYOLO 데이터셋 규격
- 근거: 사용자가 제공한 데이터셋 형식 문서.
- 생성: [libreyolo-dataset-formats](records/libreyolo/libreyolo-dataset-formats.md)
- 갱신: [index](index.md), [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md), [libreyolo-models](records/libreyolo/libreyolo-models.md), [libreyolo-model-reference](records/libreyolo/libreyolo-model-reference.md)

## [2026-11-21] query | LibreYOLO 모델별 검출 데이터 형식
- 갱신: [libreyolo-models](records/libreyolo/libreyolo-models.md), [libreyolo-model-reference](records/libreyolo/libreyolo-model-reference.md)

## [2026-11-20] schema | 상대 경로 Markdown 링크
- 갱신: [위키 규칙](../AGENTS.md)

## [2026-11-20] query | AI Hub 110 사용 계획
- 갱신: [overview](overview.md), [aihub-110-child-zone](records/datasets/aihub-110-child-zone.md), [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md)

## [2026-11-20] query | data/raw 데이터셋 구성
- 근거: `data/raw/`의 링크, 폴더, 파일 수를 확인했다.
- 갱신: [aihub-095-accident](records/datasets/aihub-095-accident.md), [aihub-101-cctv](records/datasets/aihub-101-cctv.md), [aihub-110-child-zone](records/datasets/aihub-110-child-zone.md), [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md), [overview](overview.md), [index](index.md)

## [2026-11-19] query | LibreYOLO 보행자 검출 모델
- 생성: [libreyolo-models](records/libreyolo/libreyolo-models.md), [libreyolo-model-reference](records/libreyolo/libreyolo-model-reference.md)
- 갱신: [index](index.md)

## [2026-11-16] query | 원본 데이터셋 구조와 분할 방법
- 근거: `/mnt/data1/downloads/교통데이터`의 원본 폴더와 zip을 직접 읽었다. `raw/`에 ingest한 문서는 없다.
- 생성: [aihub-101-cctv](records/datasets/aihub-101-cctv.md), [aihub-095-accident](records/datasets/aihub-095-accident.md), [aihub-110-child-zone](records/datasets/aihub-110-child-zone.md), [dataset-split-plan](plans/phase_0/data/dataset-split-plan.md)
- 갱신: [index](index.md), [overview](overview.md)

## [2026-11-16] schema | LLM Wiki 구조 생성
- 생성: `docs/AGENTS.md`, [index](index.md), [overview](overview.md), `raw/`, `wiki/` 하위 폴더
