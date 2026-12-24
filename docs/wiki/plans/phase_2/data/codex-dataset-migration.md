---
type: plan
version: "0.1.0"
status: 진행
tags: [dataset, migration, codex]
phase: [2]
sources:
  - wiki/specs/data/dataset-identity.md
  - wiki/plans/phase_2/data/dataset-migration-plan.md
  - wiki/records/datasets/dataset-migration-results.md
  - ../AGENTS.md
created: 2026-12-24
updated: 2026-12-24
---

# Codex 실행 지시문 — 데이터셋 식별 체계 전환

기존 학습·평가·검수 이력을 보존한다.
기존 이름과 신규 키로 동일한 입력을 조회한다.
작업과 보고는 한국어로 진행한다.

> [!note] 갱신됨 (2026-12-24)
> 최초 전환과 101 사본 통합까지 수행했다.
> [현재 보류 항목](../../../records/datasets/dataset-migration-results.md#2-기존-이름을-유지한-혼합본)과
> `outputs/inventory/migration-progress.md`를 대조한다.
> 최초 조사와 이동은 반복하지 않는다.
> 아래 수량은 각 단계에 착수한 시점의 기준이다.

## 기준과 권한

- 대상 브랜치는 feat/phase2-eval, 문서 검토 커밋은 b2242be8912fe7abd335706aeecafd83443e48e3이다.
- [저장소 지침](../../../../../AGENTS.md), [식별 지침 1.3](../../../specs/data/dataset-identity.md), [적용 계획 1.2](dataset-migration-plan.md) 순서로 읽는다. 작업 경로의 하위 지침도 확인한다. 기준이 충돌하면 해당 변경만 보류한다.
- 식별 정책과 판정 기준은 지침을, 실행 순서와 산출물은 계획을 따른다. 실제 브랜치가 다르면 임의 전환·초기화하지 말고 대상 작업 트리를 확인하라. HEAD가 기준 커밋과 다르면 관련 변경을 대조한 뒤 현재 구현에 맞춰라. 사용자 변경을 보존하라.
- 0~6단계는 코드·문서·테스트 작성과 격리 검증을 다룬다. 물리 이동은 검증을 마친 7단계 대상으로 한정한다. 원본 DB 쓰기, 원본 삭제·덮어쓰기, 전체 재학습·전수 재평가는 제외한다.
- 전환 코드는 [src/migrations/](../../../../../src/migrations/README.md)에 둔다. Docker 실행과 검사는 저장소 지침을 따른다. 자격 증명과 개인 경로는 기록하지 않는다.

## 단계별 실행

0. git status --short --branch, git rev-parse HEAD로 기준을 기록하라. 데이터·DVC·Docker 마운트·MLflow·FiftyOne의 실제 접근 범위와 복구 지점을 확인하라. 원본에 쓰지 않는 격리 환경을 준비하라.
1. outputs/inventory/에 datasets.csv, run-inputs.csv, conflicts.csv를 생성하라. full 19개, smoke 6개, FiftyOne 17개는 조사 전 참고값이다. 폴더·실행별 입력·등록본을 각각 실측하고 누락·추가·중복을 보고하라. 원본 보고서를 갱신하는 scripts/eval/index_runs.py는 조사 목적으로 직접 실행하지 마라.
2. 기존 모듈을 먼저 조사하고 필요한 코드와 테스트를 구현하라. 구조화된 필드에서 이름과 키를 생성하고 UID·별칭·프로필을 물리 경로에 연결하라. 기존 recorded_path, mini 추론, metadata.yaml 필드와 과거 Hydra 설정을 유지하라. 신규 발급에서는 free_name의 충돌 회피 번호를 릴리스로 쓰지 마라. 등록 목록과 실행별 연결은 따로 검증하라.
   - src/tracking/provenance.py의 dataset_hash와 split_hash 의미를 보존하라. 포인터 없는 기존 -2split 계열과 신규 -s2-v1 및 -s2-location-v1에 동일 입력을 넣어 호환 해시를 검증하라. 손상된 포인터, 누락 파일, unknown, 짧은 해시 일치만으로 자동 승인하지 마라. 지침 5절의 전체 해시와 평가 부분집합 해시는 별도로 구현하라.
3. detect-person-110-100k-640-2split-v3를 첫 후보로 과거 평가 Run → 체크포인트 → 학습 Run → 당시 데이터와 설정을 복원하라. 역방향 조회도 검증하라. 증거 부족 시 보류하고 다른 복원 가능한 사례를 찾아라. 이름에서 v3, 리사이즈, 검수 여부, 분할 방법을 확정하지 마라.
4. Hydra, train/pipeline, workflows/detection, eval/comparison, tracking/run_index 및 dataset_reports, FiftyOne 등록·검수·결과 연결을 단계적으로 통합하라. 먼저 기존 조회를 유지한 채 새 조회 결과를 대조하라. 원본 지표나 기록은 바꾸지 마라. 검증된 별칭만 메모리에서 해석하고 기존 비교 검사를 우회하지 마라.
5. 계획의 회귀 시험을 실행하라. run_resume은 기존 세션을 수정하므로 실행 폴더·체크포인트·추적 DB·아티팩트를 복제하고 원본 쓰기가 차단된 상태에서만 시험하라. FiftyOne 복제본에서 v2 검증 분할과 검수 반영 v3의 연결, View·예측·샘플 ID를 확인하라. 평가 허용 오차는 시험 전에 근거와 함께 정하라. 부분 추론을 전체 평가와 비교하지 마라. 이전 조회로 되돌리는 시험도 수행하라.
6. 검증한 매핑만 계획의 A~D 배치 순서로 로컬 등록 목록에 반영하라. 원본 경로는 유지하라. verified, unverified, conflict를 구분하고 보류 건별 근거와 해결 조건을 기록하라. 동일 입력으로 다시 실행해 UID 중복이나 불필요한 변경이 없는지 확인하라.
7. [실제 폴더 이동](dataset-migration-plan.md#7단계--검증된-폴더-이동) 전에 백업·복원과 사용 중인 작업을 확인한다. `rename-plan.csv`에 전후 경로와 의존성을 적는다. 대표 표본, 대표 전체 데이터, 나머지 통과 대상 순서로 옮긴다. 각 단계에서 지문과 연결을 검증한다. 실패하면 관련 참조를 역순으로 복구한다. 복구에 실패하면 추가 이동을 중단한다.

## 진행·중단·재개 규칙

- 각 단계 완료 조건을 확인한 후 다음 단계로 진행하라. 단계마다 승인을 기다리지 마라. 실패 범위의 전환만 중단하고 자신이 만든 해당 변경만 안전하게 되돌려라. 원인 수정과 재검증을 시도하고 독립적인 작업은 계속하라.
- 실데이터나 서비스가 없으면 임시 COCO 픽스처로 코드 검증을 진행하라. 픽스처 통과와 실데이터 통과를 구분하고 실제 검증 전에는 해당 매핑을 활성화하지 마라.
- outputs/inventory/migration-progress.md에 단계별 상태, 기준 HEAD, 변경 파일, 실행 명령, 기대값과 관측값, 증거 경로, 보류 이유, 다음 작업을 기록하라. 재개 시 이 기록과 현재 Git 변경·실제 산출물을 대조한 뒤 마지막 미완료 항목부터 시작하라. 기록만 믿고 건너뛰지 마라.
- 마지막에 git diff --check와 git status를 확인하라. 변경 요약, 기존 이름→신규 키 매핑 및 상태별 수량, 원본 보존 근거, 검사 결과와 미실행 사유, 롤백 방법, 남은 작업을 보고하라. 자동 커밋과 푸시는 하지 않는다. 별도 요청이 있을 때만 문서 → 코드 → 테스트 순서로 커밋한다.
