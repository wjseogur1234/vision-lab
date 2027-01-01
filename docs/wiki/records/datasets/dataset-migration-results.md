---
type: record
version: "0.1.2"
tags: [dataset, migration, dvc, mlflow, fiftyone]
phase: [2]
sources:
  - wiki/plans/phase_2/data/dataset-migration-plan.md
  - wiki/specs/data/dataset-identity.md
  - ../data/registry/datasets.yaml
  - ../data/registry/run-inputs.csv
  - ../src/migrations/README.md
created: 2026-12-24
updated: 2027-01-01
---

# 데이터셋 전환 결과와 이전 이름 찾기

> [!note] 갱신됨
> 2026-12-30에 가공 경로를 `full/`에서 `raw/`로 옮겼다. 아래 경로는 현재 위치다.

2026-12-30 기준으로 `raw/`에는 실제 폴더가 17개 있다.
표준 이름으로 옮긴 13개와 기존 이름을 유지한 4개다.
집계에서 호환 링크와 `metadata/`는 뺐다.
[등록 목록](../../../../data/registry/datasets.yaml)의 `releases`와 `holds`를 각각 확인한다.

## 1. 이전 이름과 현재 폴더

모든 경로는 `data/processed/raw/` 기준이다.
같은 행의 이전 이름은 같은 실제 폴더를 연다.
이전 이름으로 기록한 실험과 검수 이력은 유지했다.

| 이전 이름 | 현재 폴더 | 용도 |
|---|---|---|
| `aihub101-ped`, `person` | `aihub101-person-s3-location-v1` | 101 장소별 3분할 |
| `aihub101-ped-2split`, `person-2split` | `aihub101-person-s2-location-v1` | 기본 학습 |
| `aihub110-frames` | `aihub110-frames-v1` | 혼합본의 추출 프레임 |
| `detect-person-110-100k-frames` | `aihub110-frames-filtered-v1` | 110 전용 추출 프레임 |
| `detect-person-110-100k` | `aihub110-person-100k-s3-v1` | 원본 해상도 3분할 |
| `detect-person-110-100k-2split` | `aihub110-person-100k-s2-v1` | 원본 해상도 2분할 |
| `detect-person-110-100k-640` | `aihub110-person-100k-long640-s3-v1` | 110 축소 이미지 원본 |
| `detect-person-110-100k-640-2split` | `aihub110-person-100k-long640-s2-v1` | 검증 이미지 30,000장 |
| `detect-person-110-100k-640-2split-v2` | `aihub110-person-100k-long640-filtered-s2-v1` | 110 평가와 기본 검수 |
| `detect-person-110-100k-640-review-v1` | `aihub110-person-100k-long640-reviewed-s3-v1` | 학습 상자 12개 추가 |
| `detect-person-110-100k-640-review-v1-2split` | `aihub110-person-100k-long640-reviewed-s2-v1` | 위 보정본의 검증·테스트 통합 |
| `detect-person-110-100k-640-2split-v3` | `aihub110-person-100k-long640-reviewed-s2-v2` | 학습 상자 12개 추가·1개 제외 |
| `detect-person-all-640-2split-v2` | `multisource-person-long640-filtered-s2-v1` | 기본 평가와 모델 비교 |

기존 보고서의 혼합 v2와 110 v2는 각각 `filtered-s2-v1`이다.
110 검수 v3는 [검수 반영 2분할의 두 번째 릴리스](../../specs/data/dvc-tracking.md#110-학습-라벨-보정-v3)다.
이전 접미사와 [릴리스 번호](../../specs/data/dataset-identity.md#2-이름을-정하는-규칙)는 별도로 관리한다.

## 2. 기존 이름을 유지한 혼합본

네 폴더 모두 학습과 다른 분할 사이에 같은 이미지 27쌍이 있다.
같은 중복이 네 구성에 반복된다.
원래 배정과 라벨을 보존하고 새 릴리스 연결을 보류했다.

| 기존 폴더 | 분할 | 남겨 둔 이유 |
|---|---|---|
| `detect-person-all` | 3개 | 원본 해상도 이미지 링크와 추출 프레임의 대응표 |
| `detect-person-all-2split` | 2개 | 원본 해상도 3분할의 이미지를 공유한 통합본 |
| `detect-person-all-640` | 3개 | 기존 학습 5건의 입력이자 축소 이미지 저장 위치 |
| `detect-person-all-640-2split` | 2개 | 기본 평가용 혼합본의 `images/`가 거치는 경로 |

[기본 평가용 혼합본](../../../../configs/detection.yaml)은 학습 70,169장을 유지했다.
통합 검증 30,110장에서 [연결된 촬영 묶음](../../../../configs/prep/exclusions/aihub110-duplicates-v1.yaml) 380장을 제외했다.
남은 29,730장이 검증 대상이다.
기존 2분할을 이 릴리스의 별칭으로 바꾸면 평가 대상이 달라진다.

## 3. 조사 시점별 집계

| 시점 | 실제 폴더 | 처리 결과 |
|---|---:|---|
| 최초 조사 | 25개 | 전체 19개, 확인용 표본 6개 |
| 7단계 종료 | 25개 | 전체 13개와 표본 4개 이동, 8개 보류 |
| 확인용 표본 정리 | 19개 | 이동한 4개와 보류한 2개 제거 |
| [101 사본 통합](../../specs/data/dvc-tracking.md#101-사본-통합) | 17개 | 사본 2개를 별도 보관하고 이전 위치에 호환 링크 생성 |

최초 전환의 물리 이동은 17건이다.
이후 사본 통합 2건은 이동 건수에 더하지 않았다.
표본은 필요할 때 [다시 생성](../../../../README.md#원본에서-새로-만들기)한다.

## 4. 실행 기록과 복원 검증

[실행 입력 색인](../../../../data/registry/run-inputs.csv)에는 실행 59건의 입력 96행이 있다.
학습은 시도별로 학습과 검증을 나눈다.
비교는 두 평가를 각각 한 행으로 기록한다.

| 종류 | 실행 | 입력 행 | 판정 |
|---|---:|---:|---|
| 학습 | 5건 | 20행 | 복원 성공. 분할 중복으로 새 키 연결 보류 |
| 평가 | 32건 | 32행 | 원본과 릴리스 대조 통과 |
| 비교 | 22건 | 44행 | 양쪽 평가 입력 대조 통과 |

- **실험 재현** — 격리 환경에서 YOLOX-S를 1에폭 재개했다.
  110 검증 27,389장을 다시 평가했다.
  이미지별 판정과 지표가 일치했다. 추론 시간은 달랐다.
- **MLflow** — 기존 입력 42건과 원래 실행 ID를 대조했다.
  이전 파일 주소는 [실행 조회](../../../../README.md#데이터셋과-과거-실행-찾기)의 `current_path`로 찾는다.
- **FiftyOne** — 전환 당시 [전체 가공본 모드의 등록](../../specs/evaluation/qualitative-evaluation.md#전체-가공본-모드의-등록-기준) 17개를 보존했다.
  프레임 폴더 2개는 검수 대상에서 빠진다.
  101은 사본을 합친 뒤에도 등록 4개와 저장 뷰 46개를 유지했다.
  현재 [val 검수](../../../../README.md#val-평가와-비교-자동-연결)는 별도 볼륨을 사용한다.
- **복구** — 사본 통합 후 DVC 포인터 19개와 별도 보존본을 사용했다.
  빈 작업 공간에 폴더 17개와 링크 23개를 복원했다.
  백업과 캐시는 같은 호스트에 있다. 원격 복원은 검증하지 않았다.

### 로컬 증거와 롤백

아래 표는 이관 당시 `outputs/inventory/`에 둔 자료다.
이 폴더는 이후 정리했다. 당시 백업이 있어야 롤백할 수 있다.
현행 복원은 [DVC 복구 순서](../../specs/data/dvc-tracking.md#복구-순서)를 따른다.

| 확인할 내용 | 파일 |
|---|---|
| 최초 전환과 후속 작업 순서 | `migration-progress.md` |
| 7단계 종료 당시 결과 | `rename-plan.csv`, `rename-results.csv`, `migration-report.md` |
| 사본 통합 후 전체 대응표와 검수 이력 | `person-consolidation/current-full.csv`, `person-consolidation/review-final.json` |
| 최종 복원과 실행 대조 | `physical/restored-current.json`, `physical/postflight-current.json` |

되돌릴 때는 [사본 통합 복구](../../../../src/migrations/README.md#101-사본-통합-후-확인)를 먼저 확인한다.
이후 [실제 이동의 역순](../../../../src/migrations/README.md#복구-및-롤백)으로 복원한다.
