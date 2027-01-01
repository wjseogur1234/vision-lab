---
type: spec
version: "0.10.0"
tags: [qualitative-evaluation, visualization, error-analysis, person-detection]
phase: [2]
sources:
  - ../src/tracking/run_archive.py
  - ../src/tracking/run_identity.py
  - ../src/eval/qualitative.py
  - ../docker/compose.fiftyone-val.yaml
  - ../scripts/review/fiftyone/validation.py
  - ../scripts/review/validation_rows.py
  - ../src/tracking/review_links.py
  - ../scripts/review/fiftyone/plugins/mlflow_run/__init__.py
  - ../scripts/review/fiftyone/plugins/mlflow_run/index.js
  - wiki/specs/adr/adr-0015-fiftyone-saved-views.md
  - wiki/specs/tracking/experiment-classification-log-design.md
  - ../src/tracking/run_catalog.py
  - ../scripts/review/fiftyone/results.py
  - ../scripts/review/fiftyone/sidebar.py
  - ../scripts/review/fiftyone/features.py
  - ../scripts/review/fiftyone/sync.py
  - ../scripts/review/fiftyone/target.py
  - ../scripts/review/fiftyone/catalog.py
  - ../scripts/review/fiftyone/app.py
  - ../docker/compose.preserve.yaml
  - ../docker/compose.fiftyone-manual.yaml
  - ../scripts/review/import_validation.py
  - wiki/GLOSSARY.md
  - wiki/plans/phase_2/evaluation/evaluation-spec.md
  - wiki/specs/tracking/mlflow-tracking-spec.md
  - wiki/specs/evaluation/evaluation-protocol.md
  - wiki/specs/evaluation/quantitative-evaluation.md
  - wiki/specs/data/metadata-schema.md
  - wiki/specs/evaluation/eval-inference-architecture.md
  - wiki/records/experiments/baseline-evaluation-report.md
  - wiki/plans/phase_2/evaluation/error-analysis-strategy.md
created: 2026-12-12
updated: 2027-01-01
---

# 정성적 평가 방법

> [!note] 검수 모드 확인
> [수동 검수](../../../../README.md#검증본만-수동으로-연결)는 처음에 이미지·정답·메타데이터만 가져온다.
> 자동 검수 후 [수동 모드로 전환](../../../../README.md#기존-검증본을-수동-모드로-열기)해도 기존 결과는 남는다.
> 이때는 등록 명령을 반복하지 않고 `--catalog`로 목록만 갱신한다.
> `eval_mix-f1`과 `eval_110-f1`은 각각 같은 이름의 MLflow 실험이 사용한 `val`이다.
> [val 자동 검수](../../../../README.md#val-평가와-비교-자동-연결)는 같은 검증본을 사용한다.
> 새 실행과 직접 선택한 과거 실행의 모델별 판정과 비교를 추가한다.

정성 평가에서는 사람이 같은 장면의 정답과 예측을 대조한다.
예를 들어 배경 이미지에 오검출이 많으면 실제 사람이 보이는지 먼저 살핀다.
라벨 누락과 배경 사물의 오검출은 후속 조치가 다르다.

[사례 선별](#2-검토할-이미지를-고른다)과 [상자 대조](#3-정답과-예측을-대조한다)를 마치면
[검토 기록](#5-원인-가설을-기록하고-검증한다)에 관찰과 가설을 구분해 적는다.
[정성 평가 요구사항](../../plans/phase_2/evaluation/evaluation-spec.md#26-정성-평가-task-07)

## 1. 확인할 질문을 정한다

[정량 평가 예시](quantitative-evaluation.md#yolo9-p2-s-검증-사례)에서 군중 장면의 재현율이 낮았다.
검토 질문을 “군중 속에서 어떤 보행자를 놓치는가?”로 정한다.
같은 장면에서 찾은 사람과 놓친 사람의 크기와 겹침을 비교한다.

| 수치에서 발견한 문제 | 먼저 고를 사례 | 이미지에서 확인할 질문 |
|---|---|---|
| 군중 장면에서 미검출이 많다 | `density=crowd`, `fn > 0` | 가까이 선 두 사람을 상자 하나로 묶었는가? |
| 배경 이미지에서 오검출이 늘었다 | `is_negative=true`, `fp > 0` | 기둥을 사람으로 봤는가? 실제 사람의 라벨이 빠졌는가? |
| AP50에 비해 AP75가 낮다 | 짝짓기 IoU가 낮은 정검출 | 머리나 발이 상자 밖에 있는가? 정답 경계는 적절한가? |
| 신뢰도 기준값을 조금 높이면 재현율이 떨어진다 | 신뢰도가 낮은 정검출 | 어떤 크기나 배경의 보행자부터 제외되는가? |

오류 분석과 사례 선택에는 검증 분할(`val`)을 쓴다.
초기 데이터 검증 때도 표본 이미지에서 라벨과 좌표를 확인한다.
[분할 사용 규칙](evaluation-protocol.md#4-val과-test) · [데이터 품질 검증](../../plans/phase_2/evaluation/evaluation-spec.md#21-데이터-품질-검증-task-01)

## 2. 검토할 이미지를 고른다

검증 분할의 메타데이터와 이미지별 지표를 `file_name`으로 연결한다.
원본 이미지는 데이터셋에 둔다. 조건에 맞는 행에서 이미지 경로를 찾는다.
같은 분할의 정답과 예측은 `image_id`로 찾는다.
[메타데이터 저장 방식](../data/metadata-schema.md#2-저장-위치와-파일)

`RUN_DIR`에 완료된 val 평가 폴더의 프로젝트 상대 경로를 넣는다.
아래 예시는 [기본 메타데이터 경로](../data/metadata-schema.md#2-저장-위치와-파일)를 쓴 실행용이다.
프로젝트 루트에서 실행하면 미검출이 많은 군중 장면을 최대 5장 출력한다.

```bash
docker compose run --rm -T lab python - "${RUN_DIR:?완료된 val 평가 폴더를 지정하세요}" <<'PY'
import csv
import hashlib
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
record = json.loads((run / "run.json").read_text())
assert record["kind"] == "eval" and record["status"] == "completed"
assert record["split"] == "val"
meta = Path("data/processed/raw/metadata") / record["dataset"]["name"]
digest = hashlib.sha256((meta / "build.json").read_bytes()).hexdigest()
assert digest[:12] == record["metadata_build_hash"]
with (meta / "images.csv").open(encoding="utf-8") as stream:
    val = {r["file_name"]: r for r in csv.DictReader(stream) if r["split"] == "val"}
with (run / "per_image.csv").open(encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == len(val) == len({r["file_name"] for r in rows})
assert all(val[r["file_name"]]["image_id"] == r["image_id"] for r in rows)
crowd = [r for r in rows if val[r["file_name"]]["density"] == "crowd" and int(r["fn"]) > 0]
for row in sorted(crowd, key=lambda r: (-int(r["fn"]), r["file_name"]))[:5]:
    print({key: row[key] for key in ("image_id", "gt", "tp", "fp", "fn")})
PY
```

출력 한 줄에서 `gt`는 정답 수, `fn`은 놓친 사람 수다.
정상 종료했는데 출력이 없으면 미검출이 있는 군중 장면이 없다.
해시 검사에서 멈추면 [생성 기록](../data/metadata-schema.md#비교할-메타데이터-고정)과 평가에 쓴 메타데이터를 대조한다.

사례를 저장한 실행이라면 `qualitative/cases.csv`에서 같은 `image_id`를 찾는다.
자동 선별 목록에 없으면 `per_image.csv`의 `file_name`으로 이미지를 찾는다.
이전 3분할 P2의 예시는 `5748`이다. 당시 정답 108개 중 85개를 놓쳤다.
새 검증셋에서는 같은 ID가 같은 장면인지 `file_name`으로 확인한다.
새 실행의 `image_path`는 비어 있다. `file_name`으로 데이터셋 이미지를 찾는다.

### 자동 선별 기준

| `case_type` | 선별 방식 |
|---|---|
| `fn_heavy`, `fp_heavy` | 각각 미검출 수, 오검출 수가 많은 순서 |
| `negative_fp` | 배경 이미지 중 오검출 수가 많은 순서 |
| `low_iou_tp`, `low_conf_tp` | 이미지별 정검출 중 최저 IoU 또는 최저 신뢰도가 낮은 순서 |
| `tp_sample` | 오류가 없는 정검출 이미지에서 무작위 추출. 부족하면 정검출이 있는 전체 이미지에서 추출 |

기본값은 유형별 최대 20장, 난수 시드 0이다.
같은 이미지가 여러 유형에 속할 수 있다.
새 검증 실행에서 군중 장면만 선별하려면 두 옵션을 함께 지정한다.

```text
eval.qualitative_filter_key=density eval.qualitative_filter_value=crowd
```

필터는 메타데이터가 있을 때 사례 선별에만 적용된다.
평가 실행은 사례 표를 만든다. 검토용 JPG를 자동으로 만들지 않는다. `select_cases`는 이미지 파일 없이 선별 결과만 돌려준다.
선별 기준을 바꾸면 이 함수의 결과로 먼저 확인한다.
[평가 설정](../../../../configs/eval/evaluate.yaml) · [선별 코드](../../../../src/eval/qualitative.py) · [사례 파일 구조](eval-inference-architecture.md#53-평가-실행-폴더)

오류가 많은 장면과 함께 비슷한 조건의 성공 사례도 고른다.
같은 카메라의 연속 프레임에 결과가 몰리면 다른 장소도 확인한다.
오류 유형의 발생 비율은 전체 검증 분할에서 계산한다.

## 3. 정답과 예측을 대조한다

1. 상자를 그리기 전 이미지에서 사람의 위치와 수를 확인한다.
2. 정답 상자가 빠졌거나 어긋난 곳을 찾는다.
3. 표시한 상자와 신뢰도를 보고 모델이 찾은 사람을 확인한다.
4. 같은 프레임에서 파인튜닝 전후의 변화와 남은 오류를 적는다.

아래 색상은 기존 시각화 도구의 범례다.
FiftyOne에서는 예측 필드와 판정 값을 기준으로 읽는다.

| 상자 색 | 의미 |
|---|---|
| 초록 | 예측과 짝이 된 정답 |
| 노랑 | 짝을 찾지 못한 정답(FN) |
| 하늘색 | 정답과 짝이 된 예측(TP) |
| 주황 | 짝을 찾지 못한 예측(FP) |

기본 판정은 신뢰도 0.25, 짝짓기 IoU 0.50을 쓴다.
[정량 평가](quantitative-evaluation.md#3-전체-성능을-측정한다)와 같은 기준이다.
`matches.jsonl`의 `missed`에서 놓친 정답의 `ann_id`를 찾는다.
`best_iou`는 신뢰도 기준을 통과한 예측과의 최대 IoU다.
신뢰도 0.25 미만의 예측은 `predictions.json`에서 확인한다.
이 파일에는 추론 하한 0.001을 통과한 예측이 남는다.
[상자 색상](../../../../src/utils/visualizer.py) · [짝짓기 코드](../../../../src/eval/metrics.py)

## 4. 같은 장면에서 파인튜닝 전후를 비교한다

동일한 평가 분할을 대상으로 [비교 명령](../../../../README.md#두-평가-실행-비교)을 실행한다.
`comparison.csv`에 이미지별 `tp_a`, `tp_b`, `delta_tp`와 FP·FN의 같은 항목을 기록한다.
사람이 있는 이미지의 F1은 `2TP / (2TP + FP + FN)`이다. 한 명도 찾지 못하면 0이다.
B의 F1에서 A의 F1을 뺀 값이 양수면 개선, 음수면 저하다.
F1이 같아도 서로 다른 사람을 검출할 수 있어 `gained_ids`와 `lost_ids`를 함께 확인한다.

배경 이미지는 F1을 비워 두고 `basis=background_fp`로 표시한다. FP가 줄면 개선이고 늘면 저하다.
사람이 있는 장면의 F1 변화가 큰 순서로 먼저 고르고, 남은 자리는 배경의 FP 변화량 순서로 채운다.
동률이면 FN·FP의 절대 변화량, 파일명, 이미지 ID 순으로 결정한다.
`comparison.max_improved`와 `comparison.max_degraded`는 각 최대 순위이며 기본값은 10이다.
0으로 지정해도 CSV에는 전체 장면이 남는다.
FiftyOne은 `rank`가 있는 행과 연결한 모델의 예측·미검출 필드를 보여 준다.

[비교 폴더](eval-inference-architecture.md#56-비교-폴더) · [비교 설정](../../../../configs/eval/compare.yaml)

### FiftyOne 저장 뷰

[val 모드](../../../../README.md#val-평가와-비교-자동-연결)는 MLflow에 게시를 마친 새 평가와 비교를 검사한다.
평가 두 건을 게시한 뒤 [비교 명령](../../../../README.md#두-평가-실행-비교)을 실행해야 비교 Run이 생긴다.
[첫 조회 때 완료된 실행](../tracking/ssot-spec.md#5-별도-보존이-필요한-기록)은 MLflow Run의 **Tags**에서 각각 선택한다.
키는 `fiftyone.review`, 값은 `true`로 저장한다.
[연결 상태](../tracking/mlflow-tracking-spec.md#fiftyone-연결-상태)가 `linked`로 바뀌면
평가 또는 비교 Run의 **Overview → Description → FiftyOne**에서 사례를 연다.
목록이나 확대 화면에서 **mAP · F1**을 누른다.
점수와 다른 검수 사례가 함께 보인다.
**MLflow ↗**로 원본 Run을 연다.

```mermaid
flowchart LR
    P["평가 또는 비교 실행 중"] -->|완료 및 파일 게시| M["MLflow · FINISHED"]
    M -->|신규| R["UID · val 분할 · 파일 검증"]
    M -->|과거| S["선택 대기"]
    S -->|fiftyone.review=true| R
    R --> E["평가 · 전체와 TP·FP·FN"]
    E --> Q["cases.csv · 유형별 사례"]
    R --> C["비교 · 두 평가의 출처 확인 후 개선·악화 표시"]
    M -->|저장 뷰를 열 때 조회| T["정량 지표와 원본 링크"]
```

[동기화 작업](../../../../scripts/review/fiftyone/results.py)은 앱 시작 직후 MLflow를 조회한다.
한 차례 동기화가 끝나면 기본 15초 뒤 다시 조회한다.
실행 종료부터 화면 표시까지 걸리는 시간은 파일 크기에 따라 달라진다.
설정은 [REVIEW_SYNC_SECONDS](../../../../.env.example)로 바꾼다.
새 뷰를 저장하면 열린 앱에 갱신을 알린다.
다른 실행의 파일이 손상돼도 나머지 작업은 계속한다.
오류가 난 Run은 60초 뒤부터 다시 시도한다.

[가져오기 코드](../../../../scripts/review/fiftyone/results.py)는 게시가 끝난 유효한 Run만 읽는다.
val 모드의 대상은 검증된 `full` 릴리스의 전체 `val`이다.
[검증본 등록](../../../../scripts/review/fiftyone/validation.py)은 UID와 분할 해시를 확인한다.
같은 UID의 검증본을 재사용한다. 새 평가를 연결하면 그 안에 [모델별 필터](#모델별-라벨과-오류-필터)가 생긴다.
처음 등록할 때의 [이름 규칙](../data/dataset-identity.md#64-실행-인덱스와-검수-등록)은 평가와 비교를 구분한다.
데이터 폴더만 추가하면 화면에 나타나지 않는다.
[이미지 경로](../../../../scripts/review/validation_rows.py)는 `metadata.yaml`의 해시를 대조한 뒤 고른다.
원본 참조는 `/data/raw`를 쓴다. 나머지는 가공본의 `images/`를 따른다.
[평가 조건](../../../../src/tracking/run_identity.py)은 신뢰도 0.25, IoU 0.50이다.
모델 역할은 `finetuned`, `initial_baseline`, `candidate`, `current_best` 중 하나여야 한다.
평가에는 `predictions.json`, `matches.jsonl`, `metrics.json`, `per_image.csv`가 필요하다.
비교에는 `comparison.csv`와 양쪽 평가가 필요하다.
선택하지 않은 과거 평가는 출처와 해시만 대조한다.
해당 예측과 오류 필드는 등록하지 않는다.
나중에 그 평가를 선택하면 기존 비교 뷰에 필드를 추가한다.
컨테이너가 읽기 전용 아티팩트를 임시 경로에 연결한다.
가져온 뒤 임시 링크를 지운다.
무효 처리된 Run의 기존 뷰는 보존한다.

[이미지 연결](../../../../scripts/review/fiftyone/target.py)에는 `image_id` 또는 `coco_id`를 쓴다.
같은 분할의 모든 ID와 파일 경로를 대조한다.
데이터셋 이름만으로 일치 여부를 판단하지 않는다.

#### 전체 가공본 모드의 등록 기준

[전체 가공본 모드](../../../../README.md#전체-가공본-자동-검수)는 `val`과 `test`를 지원한다.
[등록 목록](../../../../data/registry/datasets.yaml)의 `fiftyone`에서 이름과 등록 ID를 찾는다.
통합한 101 폴더의 기존 등록은 `alias_history`에 있다.
`person`과 `aihub101-ped`는 같은 3분할을 읽는다.
`person-2split`과 `aihub101-ped-2split`은 같은 2분할을 읽는다.
각 등록의 검수 태그와 저장 뷰는 독립적으로 유지한다.
검수 화면에서 실제 폴더 이름을 선택한다. 이전 이름은 `previous_name`에서 찾는다.
101의 이전 `person`과 `person-2split` 등록에는 표준 폴더명 뒤에 `-history-person`을 붙였다.
이미지는 `/data/processed/raw/<실제 폴더>/images/`에서 읽는다.
기존 등록본을 삭제하거나 새로 등록하지 않는다.
목록의 UID와 평가 분할을 함께 확인한다.
v2와 v3가 검증 정답을 공유해도 등록 ID는 다르다.
[보존 모드](../../../../docker/compose.preserve.yaml)의 `--preserve-existing`은 자동 보강과 새 결과 가져오기를 건너뛴다.
등록 ID가 다르면 백업과 대조한다.

[전체 목록](../../../../scripts/review/fiftyone/catalog.py)은 `raw/`의 실제 폴더만 탐색한다.
호환 링크와 확인용 표본은 자동 등록에서 제외한다.
`review-`는 데이터 검수용이다. 평가와 비교는 모델명으로 찾는다.
[폴더와 등록 이름](../../records/datasets/dataset-migration-results.md#1-이전-이름과-현재-폴더)을 대조한다.
[기본 서비스](../../../../docker/compose.yaml)는 110 전용 v2의 라벨과 이미지를 연다.
혼합 v2의 평가는 `multisource-person-long640-filtered-s2-v1`에서 연다.
[실행 선택](../../../../README.md#데이터-버전과-모델-판정)은 `REVIEW_RUNS`로 제한할 수 있다.

#### 저장 뷰와 원본 실행 대조

[실행 정보](../../../../src/eval/review_results.py)에서 한국 시각 `YYYY-MM-DD-HH-MM-SS-ffffff`를 읽는다.
`run_name`은 실행 폴더명과 일치해야 한다. [MLflow 표시 이름](../tracking/mlflow-tracking-spec.md#4-run-이름-규칙)은 폴더명과 모델 키로 확인한다. 예전 시각 단독 형식과 날짜·모델 형식도 읽는다.
> [!note] 갱신됨 (2026-12-29)
> [ADR-0015](../adr/adr-0015-fiftyone-saved-views.md)에 따라 기존 시각 기반 이름을 바꿨다.
> 이전 북마크는 MLflow에서 새 뷰를 열고 다시 저장한다.

MLflow Run의 **Overview → Description → FiftyOne**에서 판정을 누른다.
FiftyOne의 **Saved Views**에서는 [공통 검색어](../../../../src/tracking/run_identity.py)를 쓴다.
[RF-DETR-S 평가 A와 비교](../tracking/experiment-classification-log-design.md#rf-detr-s-50에폭과-100에폭-비교)의 예시는 다음과 같다.

| 대상 | Saved View 예시 |
|---|---|
| 전체 평가 | `rfdetr-s · epoch50 · all` |
| 정검출 | `rfdetr-s · epoch50 · TP` |
| 오검출 | `rfdetr-s · epoch50 · FP` |
| 미검출 | `rfdetr-s · epoch50 · FN` |
| 미검출 다수 | `rfdetr-s · epoch50 · fn_heavy` |
| 개선 사례 | `rfdetr-s · epoch50 vs epoch100 · improved` |
| 악화 사례 | `rfdetr-s · epoch50 vs epoch100 · degraded` |

평가 뷰의 지표는 해당 분할 전체에서 계산한 값이다.
MLflow의 `eval/<분할>/AP50-95`와 `eval/<분할>/fixed/f1`을 표시한다.
상세 보기에는 AP50, Precision, Recall과 TP·FP·FN 상자 수가 있다.
비교 뷰는 `delta/coco`와 `delta/fixed`의 B − A를 표시한다.
지표가 없으면 대시(—)로 표시한다.
이미지 필터와 사례 수에 따라 전체 지표를 다시 계산하지 않는다.

`qualitative/cases.csv`의 유형마다 저장 뷰를 만든다.
`fn_heavy`, `fp_heavy`, `negative_fp`, `low_iou_tp`, `low_conf_tp`, `tp_sample`이 대상이다.
사례가 있는 유형만 만들고 CSV 순서를 지킨다.
같은 이미지가 여러 유형에 들어갈 수 있다.
사례 파일이 없어도 전체와 TP·FP·FN은 열린다.
원인과 검수 메모는 [별도 검토용 표](#검토용-표-만들기)에 작성한다.

`test` 결과는 체크포인트 뒤에 `test`를 표시한다.
비교 순서는 A, B다. 순위가 있는 방향만 만든다.
모델이 다르면 `yolo9-s best vs yolo9_p2-s best · improved`처럼 양쪽을 표시한다.
이름이나 URL이 겹치면 새 뷰에 MLflow Run ID 앞 8자를 붙인다.
이미 연결한 판정 뷰의 주소는 보존한다.
계속 겹치면 12자, 전체 ID 순으로 늘린다. MLflow ID가 없으면 로컬 UUID를 쓴다.

목록과 개별 이미지 상단의 **MLflow ↗** 버튼으로 검수 중인 Run을 새 탭에서 연다.
예를 들어 `rfdetr-s · epoch50 · FP`에서는 50에폭 평가 Run으로 이동한다.
`rfdetr-s · epoch50 vs epoch100 · improved`와 `degraded`에서는 같은 비교 Run으로 이동한다.
원래 탭의 검수 화면과 선택한 이미지는 유지된다.
이미지 목록의 가로 공간이 부족하면 **⌄ (More items)** 메뉴에서 **MLflow ↗**를 찾는다.

[도구 모음 플러그인](../../../../scripts/review/fiftyone/plugins/mlflow_run/index.js)은 뷰를 열 때
[서버](../../../../scripts/review/fiftyone/plugins/mlflow_run/__init__.py)에서 현재 데이터셋과 저장 뷰에 연결된 Run을 확인한다.
등록된 Run이 하나이고 MLflow의 실행 ID, 작업 종류, 완료 상태와 자동 생성 주소가 일치해야 버튼이 활성화된다.
일반 검수 뷰와 연결이 불확실한 뷰에서는 버튼을 비활성화한다.
MLflow가 응답하지 않았다면 서버가 복구된 뒤 해당 뷰를 다시 연다.

뷰 설명 위쪽에 현재 실험명, 실행 시각과 MLflow Run 주소를 표시한다.
아래쪽에는 기존 설명과 이전 실험명이 남을 수 있다.
[링크 생성 코드](../../../../src/tracking/review_links.py)는 확인된 뷰만 MLflow 설명에 반영한다.
링크가 없으면 검수 앱 로그와 [검수 설정](../../../../README.md#val-평가와-비교-자동-연결)을 확인한다.

`train`, `val`, `review-pending-4`, `review-added-v1`, `review-votes-4plus`는 데이터 검수용 이름을 유지한다.

- `dataset.info["evaluations"]["eval_<UUID 앞 8자>"]`에 전체 평가 UUID와 모델 ID, 실험명, 해시, 필드명과 뷰 이름을 기록한다.
- `dataset.info["comparisons"][<비교 UUID>]`에 비교 실행 정보, 양쪽 평가 UUID와 모델 ID, 뷰 이름을 기록한다.
- 예측 필드 `pred_<UUID 앞 8자>`와 미검출 필드 `eval_<UUID 앞 8자>_fn`을 재사용한다.
- 기존 자동 뷰의 실행 ID 또는 조건을 대조해 이름을 바꾼다. 필터와 기존 설명은 보존한다.
- 전체 ID를 붙여도 이름이 겹치거나 평가 필드의 UUID 접두사가 충돌하면 가져오기를 중단한다.
- 완료된 평가가 없으면 결과 뷰를 만들지 않는다. 재평가나 데이터셋 재생성은 필요하지 않다.

### 모델별 라벨과 오류 필터

다음은 과거 평가를 선택한 뒤의 예시다.
[혼합 검증본](http://127.0.0.1:5151/datasets/eval_mix-f1)에서 `yolo9_p2-s · best100 · fn_heavy`를 연다.
상단 **mAP · F1**에서 모델 ID를 확인한다.
이 뷰의 모델은 `yolo9_p2-s.04c4875f.best100`이다.
`9aa846ea`는 평가 UUID의 앞 8자리다.

| 기존 LABELS | 현재 그룹 | 필드와 용도 |
|---|---|---|
| `ground_truth` | GROUND TRUTH | 모든 모델이 공유하는 정답 |
| `pred_9aa846ea` | YOLO9-P2-S · BEST100 | `result`로 정검출(`tp`)과 오검출(`fp`) 구분 |
| `eval_9aa846ea_fn` | YOLO9-P2-S · BEST100 | 놓친 정답 상자와 `best_iou` |
| 신규 | YOLO9-P2-S · BEST100 | `tp_9aa846ea`, `fp_9aa846ea`, `fn_9aa846ea`는 이미지별 상자 수 |

두 평가와 비교를 선택한 뒤 `improved`에서 두 그룹을 연다.
BEST는 `7e5b4fa8`, BEST100은 `9aa846ea`다.
공통 정답은 한 번만 표시한다.
TP·FP·FN 전용 뷰는 해당 판정의 상자만 표시한다.
이미지별 개수는 세 판정 모두 원래 값을 쓴다.

오후의 혼잡한 장면에서 놓친 작은 사람을 찾으려면 다음과 같이 설정한다.

1. **ENVIRONMENT**에서 `time_of_day = afternoon`을 선택한다.
2. **SCENE**에서 `density = crowd`를 선택한다.
3. **YOLO9-P2-S · BEST100**에서 `fn_9aa846ea`의 최솟값을 10으로 설정한다.
4. `eval_9aa846ea_fn`을 펼친다. `size_bucket = small`을 선택한다.
5. 화면 가장자리에 닿은 상자는 `touches_border = True`로 좁힌다.

**SOURCE**에서 출처와 `source_media_type`을 고른다.
**DATASET**에서 분할과 이미지 ID를 고른다.
검증본의 가로·세로 크기는 **METADATA**에서 확인한다.
**IMAGE**에서 해상도 분류를 고른다.
일부 출처는 날씨와 시간대가 `missing`이다.
[상자 속성](../../../../scripts/review/fiftyone/features.py)은 정답·TP·FN에 정답 상자 크기를 쓴다.
FP는 예측 상자 크기를 쓴다. `area_px`는 픽셀 면적이다.

[동기화 코드](../../../../scripts/review/fiftyone/sidebar.py)는 `per_image.csv`와 `metrics.json`을 대조한다.
저장한 상자 수도 이미지별로 확인한다.
평가에 기록한 빌드 해시로 [메타데이터](../data/metadata-schema.md)를 확인한다.
`data/processed/raw/metadata/<대표 이름>/`의 `images.csv`와 `objects.csv`를 읽는다.
분할과 이미지 ID, 파일명, 정답 ID와 좌표를 대조한다.
빌드 기록이 없으면 COCO 정답에서 인원 구간과 상자 속성을 구한다.
해시가 다른 자료는 연결하지 않는다.
val 모드에서 이미지별 집계 해시가 없으면 연결 오류로 표시한다.

[그룹 설정](../../../../scripts/review/fiftyone/sidebar.py)은 기존 예측 필드명을 유지한다.
같은 그룹명이 겹치면 평가 UUID 앞 8자를 덧붙인다.
필드의 `info.vision_lab`에 모델 ID와 두 실행 ID를 기록한다.
자동 생성한 저장 뷰의 표시 필드만 확장한다.
평가를 다시 실행하거나 MLflow 지표를 바꾸지 않는다.

### YOLO9-P2-S 검증 사례

아래 표는 과거 0에폭 초기화 확인 기록이다.
당시 `run-020`과 `run-002`의 비교 그림은 정리 과정에서 삭제했다.
아래 파일명은 당시의 식별자다.
새 비교에서는 학습한 YOLO9-S와 P2의 v2 평가 실행을 지정한다.

| 이미지와 파일 | 공통 기준의 집계 | 육안 관찰과 해석 |
|---|---|---|
| `4900` · `improved_01_id4900.jpg` | FN 67 → 32, FP 0 → 5 | 양쪽 인도에서 새로 찾은 사람이 보인다. 여전히 노란 상자가 남는다. |
| `5114` · `degraded_01_id5114.jpg` | 정답 0개, FP 0 → 17 | 인도에 사람이 보인다. 라벨 누락을 먼저 검토한다. |
| `5748` · 학습 가중치의 `qualitative/fn_heavy/01_id5748.jpg` | TP 23, FP 2, FN 85 | 먼 횡단보도에 작은 노란 상자가 몰려 있다. 상자 크기와 사람 간 겹침을 따로 살핀다. |

세 장은 모두 역곡남부역사거리에서 촬영했다.
`5748`은 야간처럼 보인다. 기록된 시간대는 `afternoon`이다.
메타데이터와 관찰이 다르면 두 값을 검토 기록에 남긴다.
[기존 관찰 기록](../../plans/phase_2/evaluation/error-analysis-strategy.md#11-확인한-대표-실패비교-사례) · [P2 초기화 확인](../../records/experiments/baseline-evaluation-report.md#부록-p2-초기화-확인)

## 5. 원인 가설을 기록하고 검증한다

### 검토용 표 만들기

> [!warning] 평가 폴더의 `qualitative/cases.csv`는 읽기 전용으로 사용한다.
> 기본 환경에서 게시한 파일은 [MLflow 원본을 가리키는 링크](../../../../src/tracking/run_archive.py)다.
> 링크를 따라 원본을 편집하면 [검수 파일 해시 검사](../../../../src/tracking/run_catalog.py)가 실패한다.

검토용 표는 직접 만든다. 아래 명령은 선별된 행의 식별자와 근거만 읽는다.
프로젝트 루트에서 실행한다. 예시는 혼합 검증본의 YOLO9-P2-S BEST100 평가다.
다른 평가를 검토하려면 [실행 목록](../../../../outputs/workspace/detect/experiments.csv)에서
`kind=eval`인 행의 `run_name`으로 마지막 폴더명을 바꾼다.

```bash
RUN_DIR=outputs/workspace/detect/2026-12-23-13-47-42-741160
docker compose run --rm --no-deps -T lab python - "$RUN_DIR" <<'PY'
import csv
import json
import sys
from pathlib import Path
from uuid import UUID

run = Path(sys.argv[1])
record = json.loads((run / "run.json").read_bytes())
if record["kind"] != "eval" or record["status"] != "completed":
    raise SystemExit("완료된 평가 폴더를 지정하세요.")
uid = str(UUID(record["run_id"]))
with (run / "qualitative/cases.csv").open(encoding="utf-8-sig", newline="") as src:
    rows = [(uid, r["case_type"], r["image_id"], r["reason"], "", "")
            for r in csv.DictReader(src)]
dest = Path("outputs/fiftyone/notes") / f"{uid}.csv"
dest.parent.mkdir(parents=True, exist_ok=True)
with dest.open("x", encoding="utf-8", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["run_id", "case_type", "image_id", "reason", "review_cause", "review_note"])
    writer.writerows(rows)
print(dest, len(rows))
PY
```

출력한 `outputs/fiftyone/notes/<평가 UUID>.csv`를 연다.
예시의 120행은 고유 이미지 116장에 해당한다.
같은 이미지가 여러 유형에 들어가므로 `run_id`, `case_type`, `image_id`를 함께 유지한다.
이미 파일이 있으면 `FileExistsError`로 중단한다. 기존 파일에서 검토를 이어 간다.
원본 표가 없으면 [사례 선별 설정](#자동-선별-기준)을 확인한다.

### 원인과 관찰 기록하기

`reason`은 자동 선별 근거다.
검토용 표의 `review_cause`와 `review_note`만 채운다.
원인이 불분명하면 관찰한 사실과 추가 확인 사항을 메모한다.
아래는 이미지 `5748`의 검토 기록 예시다.

| 항목 | 기록 예시 |
|---|---|
| `reason` | `fn=85,gt=108,tp=23` |
| `review_cause` | `small_object` |
| `review_note` | 원거리 횡단보도에서 작은 상자가 겹친다. 비슷한 크기에서 겹침이 적은 장면도 확인한다. |

예측을 재사용해 평가하면 새 실행에 사례 표가 생긴다.
기존 표에 적은 검토 메모는 자동으로 옮겨지지 않는다.
분석 보고서에도 평가 UUID와 사례 유형, 이미지 ID를 적는다.
검토용 표는 MLflow나 FiftyOne에 자동으로 올라가지 않는다.
[별도 백업](../tracking/ssot-spec.md#5-별도-보존이-필요한-기록)에 포함한다.
[검토 항목과 원인 코드](eval-inference-architecture.md#53-평가-실행-폴더) · [저장 범위](../tracking/mlflow-tracking-spec.md#77-artifacts)

후속 실험에서는 검토한 장면을 포함한 전체 `val`로 가설을 검증한다.
아래는 원거리 보행자에 대한 실험 설계 예시다.

| 단계 | 내용 |
|---|---|
| 원인 가설 | 영상 축소로 작은 보행자의 윤곽이 사라져 미검출이 늘어난다. |
| 변경 | 같은 원본에서 긴 변이 640 px, 960 px인 입력을 각각 만든다. 분할과 가중치를 고정한다. |
| 평가 | 예측을 같은 평가 좌표계로 복원한다. 같은 정답과 크기 구간으로 군중 재현율과 소형 AP를 비교한다. |
| 판정 | 목표 예시는 군중 재현율 +8%p 이상, 소형 AP +0.040 이상이다. 전체 정밀도, 배경 오검출, 처리 지연도 함께 확인한다. |

입력 크기를 바꾸면 기본 비교 도구의 고정 조건과 달라진다.
해상도 실험은 변경한 조건과 측정 결과를 별도 표에 기록한다.
[비교 조건](evaluation-protocol.md#10-비교-규칙) · [후속 실험 설계](../../plans/phase_2/evaluation/error-analysis-strategy.md#2-개선-전략-및-실험-설계)
