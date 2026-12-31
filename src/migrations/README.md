# 데이터셋 식별 체계 전환

초기 전환은 [식별 지침](../../docs/wiki/specs/data/dataset-identity.md) 1.3과
[계획 1.2](../../docs/wiki/plans/phase_2/data/dataset-migration-plan.md)의
`b2242be` 작업 공간을 대상으로 한다. 같은 이름의 다른 데이터셋에 적용하지 않는다.
실행 위치는 프로젝트 루트다. 모든 Python 명령은 `lab`에서 실행한다.
검수 DB 도구만 FiftyOne 서비스 이미지에서 실행한다.

## 현행 복원

[등록 근거](../../data/registry/validation.csv)와 [실행 색인](../../data/registry/run-inputs.csv)을 사용한다.
[현행 복원 검증](../../docs/wiki/specs/data/dvc-tracking.md#복구-순서)은 주 DVC 캐시와 외부 원본, 보조 자료를 사용한다.
`outputs/inventory/`는 폐기했다. 이전 이관 및 롤백 도구는 당시 백업이 있어야 실행할 수 있다.
아래는 이관 당시의 절차와 경로다. 현행 운영 환경에서 실행하지 않는다.

## 전환 당시 상태 확인

[전환 결과와 대응표](../../docs/wiki/records/datasets/dataset-migration-results.md)에서 이전 이름과 현재 폴더를 찾는다.
초기 `rename-plan.csv`에는 이후 제거한 표본과 통합한 사본도 나온다.
당시 검증 기록은 `outputs/inventory/` 아래에 있었다.

| 확인할 대상 | 상대 경로 |
|---|---|
| 전체 19개 이름과 실제 폴더 17개 | `person-consolidation/current-full.csv` |
| 이전 101 검수 등록 4개와 저장 뷰 | `person-consolidation/review-final.json` |
| 현행 포인터와 공유 링크 복원 | `physical/restored-current.json` |
| 기존 실행과 입력 연결 | `physical/postflight-current.json` |
| 검수 이름과 ID, 경로 및 샘플 해시 | `fo-names/report.json` |
| 운영 Chrome 화면과 응답 검사 | `browser/names-live.json` |
| MLflow 전환 전후 DB와 아티팩트 대조표 | `mlflow-names/plan.json` |
| MLflow의 이전 Run Name과 날짜·모델 표시명 | `mlflow-names/run-names.json` |
| MLflow의 전체 폴더명과 모델명 및 검증 결과 | `mlflow-names/folder-names.json`, `mlflow-names/titles-folder-live/checks.json` |
| MLflow 운영 Chrome 실험 목록 및 실행 검사 | `mlflow-names/titles-live/experiments.png`, `mlflow-names/titles-live/checks.json` |

- [릴리스 목록](../../data/registry/datasets.yaml)의 `path`가 현행 위치다.
- [실행 색인](../../data/registry/run-inputs.csv)에서 역할과 사용 분할을 확인한다.
- 로컬 `outputs/inventory/migration-progress.md`에서 실행과 판정을 확인한다.
- `outputs/inventory/rename-plan.csv`에서 물리 이동 상태를 확인한다.
  `renamed`만 이전 폴더가 실제로 이동한 경우다.

### MLflow 실험과 데이터셋 이름 복구

Run Name을 변경한 뒤에는 [표시 이름 도구](dataset_identity/mlflow_run_names.py)로 먼저 확인한다.
이 도구는 실행 중인 MLflow의 API를 사용한다. `folder-verify`로 전체 폴더명과 모델 키를 대조한다.
날짜와 모델명만 있던 단계로 복구하려면 `folder-rollback`까지 실행한다.
모델명을 추가하기 전으로 되돌릴 때만 이어서 `verify`와 `rollback`을 실행한다. 다른 변경이 있으면 중단한다.

```bash
docker compose run --rm -T --no-deps -e PYTHONPATH=/app/src:/app lab python -m src.migrations.dataset_identity.mlflow_run_names folder-verify
docker compose run --rm -T --no-deps -e PYTHONPATH=/app/src:/app lab python -m src.migrations.dataset_identity.mlflow_run_names folder-rollback
docker compose run --rm -T --no-deps -e PYTHONPATH=/app/src:/app lab python -m src.migrations.dataset_identity.mlflow_run_names verify
docker compose run --rm -T --no-deps -e PYTHONPATH=/app/src:/app lab python -m src.migrations.dataset_identity.mlflow_run_names rollback
```

[전환 도구](dataset_identity/mlflow_names.py)는 MLflow 3.18.0 SQLite와 2026-12-24 입력 색인을 대상으로 한다.
로컬 `outputs/inventory/mlflow-names/`에 온라인 백업 `before.db`와 검증한 `after.db`, 아티팩트 사본을 보관한다.
`prepare`는 복사본만 변경한다. `rehearse`는 복제본 교체, 복구, 재교체를 확인한다.
운영 DB의 `apply`와 `rollback`은 서버를 중지한 상태에서만 실행한다.

전환 후 새 기록이 생겼으면 전체 복구를 중단한다. 새 기록이 없는 경우에만 아래 명령으로 직전 DB를 복원한다.
검사 실패 시 기존 DB가 유지된다. 이 경우 서버를 다시 시작하고 차이를 확인한다.

```bash
docker compose stop mlflow
docker compose run --rm -T --no-deps -e PYTHONPATH=/app/src:/app lab python -m src.migrations.dataset_identity.mlflow_names rollback
docker compose up -d --no-deps mlflow
```

### FiftyOne 이름 전환과 복구

지침 1.4의 후속 전환은 등록 ID와 샘플 ID를 그대로 둔다.
`review_paths.py`는 운영 DB의 잠금 백업에서 분리한 `/work/clone`만 처리한다.
`EXPECTED_DB_HASH`가 원본과 일치해야 한다. 원본과 대상 파일의 동일성 및 경로 외 샘플 해시를 확인한다.
운영 앱을 멈춘 뒤 `review_switch.py apply`로 교체했다.
볼륨 안의 `/state/before-review-names`는 교체 직전 원본이다.

즉시 복구할 때는 앱을 중지하고 아래 명령으로 DB를 되돌린다.
이후 검수가 추가되면 해시가 달라져 복구가 중단된다. 이때는 새 이력부터 별도 보존한다.

```bash
docker compose stop fiftyone
docker compose run --rm -T --no-deps \
  -v "$PWD/outputs/inventory/fo-names:/work:ro" \
  -v "$PWD/src/migrations/dataset_identity:/migration:ro" \
  fiftyone python /migration/review_switch.py rollback
```

복원 성공 후 이름 전환 직전 판본(`fa3e4ae`)의 등록 목록과 검수 코드, Compose 설정을 함께 사용한다.
[보존 모드](../../docker/compose.preserve.yaml)로 시작해 이전 등록 ID와 저장 뷰를 대조한다.
[격리 설정](../../docker/compose.isolate.yaml)과
[브라우저 검증 설정](../../docker/compose.mlflow-browser.yaml)도 `docker/`에 있다.
프로젝트 루트에서 `--env-file .env`를 지정한다.
예를 들어 `docker compose --env-file .env -f docker/compose.yaml -f docker/compose.preserve.yaml config --quiet`로 보존 모드를 확인한다.
  `physical/<UID>/verified.json`에는 이동한 inode와 전체 해시가 있다.
- `held`의 원인과 재시도 조건은 `conflicts.csv`와 결과 보고서에 있다.
  전환 이후의 변경은 진행 기록에서 확인한다.

### 101 사본 통합 후 확인

이전 전환 계획에서 보류한 `person`과 `person-2split`은 각각 3분할과 2분할 표준본의 상대 링크다.
검수 등록 네 개의 ID와 View는 유지한다. [이전 포인터](../../docs/wiki/specs/data/dvc-tracking.md#101-사본-통합)는 별도 공간에서만 복원한다.
`outputs/inventory/person-consolidation/`에 통합 전후 증거와 복귀 자료를 둔다.

```bash
docker compose run --rm lab python src/migrations/dataset_identity/consolidate_person.py
```

위 명령은 조회와 원본 대조만 수행한다.
사본 통합만 되돌릴 때는 검수·학습 쓰기를 먼저 멈춘다.
그 뒤 같은 명령에 `--rollback`을 붙인다. 최초 마이그레이션의 폴더 롤백보다 먼저 실행한다.
`originals/`의 두 폴더와 `journal.json`이 필요하다.

```bash
docker compose run --rm lab python src/migrations/dataset_identity/links.py
docker compose run --rm lab python src/migrations/dataset_identity/audit_dataset_identity.py full/aihub110-person/100k-long640-filtered-s2/v1
docker compose run --rm lab python scripts/eval/find_dataset_runs.py full/aihub110-person/100k-long640-filtered-s2/v1
```

## 코드 위치

| 작업 | `dataset_identity/` 아래 도구 | 실행 조건 |
|---|---|---|
| 최초 목록·복원 | `baseline/snapshot.py`, `scan.py`, `external.py`, `restore_checks.py`, `historical.py`, `pilot.py` | 이동 전 보존본에서만 실행한다 |
| 검수 복제 | `baseline/backup.py`, `clone.py`, `restore_collections.py`, `audit_collections.py` | 백업은 읽기 전용이다. 복원은 운영 볼륨 대신 복제 전용 폴더를 마운트한다 |
| 검수 회귀 | `baseline/review_check.py`, `catalog_check.py`, `app_check.py`, `serve.py`, `browser.py` | 같은 복제 DB의 서버를 한 번에 하나만 연다. 브라우저 검증에는 별도 Chrome과 Playwright가 필요하다 |
| 실행 회귀 | `isolate.py`, `isolated_runs.py`, `index_check.py`, `compare_check.py`, `rollback_check.py`, `build_check.py` | 별도 실행·체크포인트·DB·아티팩트와 격리 마운트가 필요하다 |
| 입력과 배치 | `lineage.py`, `frames.py`, `verify_runs.py`, `batches.py`, `check_batch.py` | 복원 지문과 실제 분할을 대조한다. A~D 발행은 이동 전에 끝낸다 |
| 물리 이동 | `plan.py`, `rehearse.py`, `physical.py`, `stage.py` | 원본 기준, 기동 중인 서비스, 잠금, 복구 증거를 확인한다 |
| 복구 시험 | `links.py`, `restore_check.py`, `postflight.py` | DVC 캐시와 비추적 데이터 보존본이 필요하다 |
| 101 사본 통합 | `person_check.py`, `baseline/person_review.py`, `consolidate_person.py` | 통합 전 조사, 검수 DB 대조, 링크 생성과 복구를 구분한다 |

## 복제 실행

복제본이 준비된 경우에만 아래 형태로 실행한다.
[호스트 경로](../../README.md#docker-호스트-경로)의 `MIGRATION_DIR`로 사본의 위치를 지정한다.
예를 들어 `MIGRATION_COPY=isolated`를 먼저 지정한다.
그다음 `MIGRATION_DIR=${OUTPUTS_DIR}/inventory/${MIGRATION_COPY}`를 지정한다.
[격리 설정](../../docker/compose.isolate.yaml)은 사본 안의 DB와 아티팩트를 함께 사용한다.
운영 MLflow 아티팩트와 외부 백업은 별도로 마운트하지 않는다.
테스트 URI는 컨테이너 안의 `127.0.0.1:5500`이다.
재개 단계는 복제본의 100에폭 종료본에서 한 번만 실행한다.
운영 실행이나 운영 추적 서버로 바꾸지 않는다.

```bash
docker compose --env-file .env -f docker/compose.yaml -f docker/compose.isolate.yaml \
  run --rm -T --no-deps lab python src/migrations/dataset_identity/index_check.py
```

## 복구 및 롤백

1. 새 학습·평가를 중단하고 검수 중인 쓰기가 없는지 확인한다.
2. `outputs/inventory/physical/`의 초기 목록과 UID별 `journal.json`을 확인한다.
   초기 백업은 `outputs/inventory/recovery-b2242be/`에 있다.
3. 작업 중 생긴 변경은 먼저 별도로 보존한다.
   되돌릴 UID는 실제 이동 목록에서만 고른다. 여러 건은 이동 역순으로 처리한다.
4. 아래 명령의 `<UID>`를 해당 값으로 바꾼다.

```bash
docker compose run --rm lab python src/migrations/dataset_identity/physical.py rollback '<UID>'
```

5. 원본 설정과 기존 링크를 확인한다. 생성한 파일은 UID별 `withdrawn/`으로 회수한다.
   `rolled-back.json`에서 복구 후 해시를 확인한다.
   `physical/stop`이 있으면 복구 실패 원인을 해결할 때까지 이동을 중단한다.
6. 전체 전환을 취소할 때는 서비스 마운트와 실행 설정을 이전 버전과 대조한다.
   사용자 수정이 있는 파일은 자동 덮어쓰지 않는다. 운영 DB는 복제본으로 교체하지 않는다.

물리 이동을 반복하려면 원본 계획과 현행 상태부터 대조한다.
`physical.py apply remaining`은 두 대표 단계가 검증된 뒤에만 쓴다.
기존 작업이 끝난 UID는 건너뛴다.
백업은 같은 호스트에 있다. 원격 보존 여부는 따로 확인한다.
