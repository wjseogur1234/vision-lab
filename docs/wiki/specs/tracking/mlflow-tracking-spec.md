---
type: spec
version: "0.5.0-draft.15"
tags: [mlflow, experiment-tracking, training, evaluation, spec]
phase: [1, 2]
sources: ["wiki/records/libreyolo/libreyolo-mlflow.md", "wiki/specs/training/training-logging-design.md", "wiki/specs/adr/adr-0004-short-run-dataset-names.md", "wiki/specs/adr/adr-0006-mlflow-experiment-names.md", "wiki/specs/adr/adr-0009-experiment-classification-and-log-separation.md", "wiki/specs/adr/adr-0011-detect-output-hierarchy-and-run-naming.md", "wiki/specs/tracking/experiment-classification-log-design.md", "wiki/plans/phase_2/roadmap/phase2-plan.md", "wiki/specs/evaluation/evaluation-protocol.md", "wiki/GLOSSARY.md"]
created: 2026-11-29
updated: 2026-12-20
---

# MLflow 실험 기록 규격

모든 모델 학습과 평가의 MLflow 기록 기준을 정의한다.
1~6절은 학습 실행, 7절은 평가 실행의 규칙이다.
[실험과 실행](../../GLOSSARY.md#학습과-실험-기록) · [모델 역할](../../GLOSSARY.md#모델-비교)
학습 상태는 로컬의 `run.json`을 기준으로 본다.
호환성 변경 사항은 학습 실행 기록 설계에 정리했다.
[학습 실행 기록 설계](../training/training-logging-design.md#호환성-기준)

## 1. 적용 범위

- `scripts/train/run_training.py`로 실행하는 모든 학습에 적용한다.
- 기본 학습과 `experiment=baseline`은 `tracking=mlflow`를 사용한다.
  `experiment=baseline`은 `person`을 기본 100에폭 학습한다.
  결과는 `outputs/runs/detect/train/<실행명>/`에 저장한다.
- [P2 기준 가중치 생성](../../../../configs/train/experiment/p2_baseline.yaml)은 `experiment=p2_baseline`으로 실행한다.
  `weights/baseline/v1/<run_id>/`에 0에폭 가중치를 저장한다. 기본 추적은 `none`이다.
- 스모크 학습은 기본 설정에서 `person-mini`로 1에폭 실행한다.
  `tracking=none`만 허용한다. MLflow를 켜면 학습 전에 중단한다.
  결과는 `outputs/runs/detect/smoke/<실행명>/`에 저장한다.
  [스모크 설정](../../../../configs/train/experiment/smoke.yaml) · [학습 시작 조건](../../../../src/train/pipeline.py)
- 신규 학습에서 `tracking=none`을 지정하면 로컬에만 기록한다.
  `run.json`의 `mlflow_run_id`는 `null`이다.
  [조회 예시](../../plans/phase_1/tracking/training-naming-plan.md#실제-실행-기록-확인)
- 재개는 기존 실행의 MLflow Run ID를 따른다.
- `scripts/eval/evaluate.py`의 평가 Run은 7절을 따른다(2026-12-11 추가).

## 2. 서버와 저장소

MLflow에서 experiment는 관련 run을 묶는다.
각 run은 파라미터, 지표, 태그를 기록한다.
설정 파일과 가중치는 artifact로 저장할 수 있다.
아래 서버 구성과 이름 규칙은 이 프로젝트에서 정한다. [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/)

### MLflow 서버 기본값

프로젝트가 쓰는 버전은 MLflow 3.18.0이다.
아래 경로는 빈 폴더에서 옵션 없이
`mlflow server`를 시작할 때 적용된다.
경로의 기준은 서버를 시작한 폴더다. [MLflow 서버 CLI](https://mlflow.org/docs/latest/api_reference/cli.html)

| 생성 조건 | 기본 경로 | 내용 |
|---|---|---|
| 새 서버 시작 | `./mlflow.db` | 실험, run ID, 파라미터, 지표, 태그를 담는 SQLite DB |
| run에 파일 업로드 | `./mlartifacts/` 아래 | 학습 코드나 로거가 등록한 파일 |

새 서버는 3.7.0부터 SQLite를 기본으로 쓴다.
기존 파일 저장소 `./mlruns/`가 있으면 계속 쓸 수 있다. [MLflow 저장소 변경 안내](https://mlflow.org/docs/latest/self-hosting/)

### 프로젝트 서버 설정

- `compose.yaml`의 `mlflow` 서비스 1개가 SQLite DB에 쓴다.
- 학습 컨테이너는 `http://mlflow:5000`으로 기록을 보낸다.
- DB 파일은 `outputs/mlflow/mlflow.db`에 둔다.
- artifact는 `outputs/mlflow/artifacts/`에 둔다.
- 호스트 포트는 `127.0.0.1:5000`에만 연다. 원격 접속은 SSH 포트 포워딩을 쓴다.
- 서버 이미지의 `mlflow` 버전은 학습 컨테이너와 맞춘다.

> [!note] 0.3.0 발행
> 2026-12-06에 2차 검증을 근거로 발행했다. [학습 기록 설계 0.2.0 검증 결과](../training/training-logging-design.md#2차-검증-결과)
> 3절, 4절, 5.2절의 이름과 태그 규칙을 바꿨다. [ADR-0004](../adr/adr-0004-short-run-dataset-names.md)
> 최초 실행의 experiment와 표시 이름은 재개 시에도 유지한다.
> 이전 규칙: experiment `ped/aihub101/phase1`, 실행 폴더 `<모델>_<데이터셋>`, 반복 시 `-vN`.

> [!note] 0.5.0-draft.1 갱신 (2026-12-11, [ADR-0009](../adr/adr-0009-experiment-classification-and-log-separation.md) 승인)
> 아래 규칙으로 MLflow 실험 분리·Run 이름·Taxonomy·Config Diff·네이티브 Dataset/Model 기록을 승격했다(`1B, 2A, 3A, 4A, 5A, 6A`).
> 상세 규격은 [실험 분류와 기록 설계](experiment-classification-log-design.md)를 따른다.
> - Experiment 2개 운영: `person-detection/train`, `person-detection/eval` (`mlflow.experimentKind=custom_model_development`). `smoke`는 로컬 전용이며 MLflow 기록 금지(`1B`). 기존 `person-detection`(26건)은 읽기 전용 보존.
> - 로컬 폴더 구조 및 1:1 Run Name([ADR-0011](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md)): `outputs/mlflow/`를 제외한 모든 `detect` 산출물을 `outputs/runs/detect/` 아래로 통합하고 `run-NNN` 접두사·모델 우선 순서를 쓴다.
>   `outputs/runs/detect/train/run-NNN__<model>__<target>-<method>__<ds>/`, `outputs/runs/detect/eval/run-NNN__<model_short>__<split>__<role_short>__<method>/`, `outputs/runs/detect/infer/run-NNN__<model_short>__<split>/`, `outputs/runs/detect/smoke/run-NNN__<model>__smoke/`, `outputs/runs/detect/eval/data/<dataset>/`.
> - 평가 아티팩트 경량화: `per_image.csv`·`qualitative/*.jpg`·`predictions.jsonl`·`matches.jsonl` 제외, `config_diff.json` 추가(`4A`).
> - 네이티브 Dataset·Model: `MetaDataset`+`mlflow.log_input`(`5A`), `create_external_model`+`log_metrics(model_id, dataset)`+Model Registry `person-detector`(`@champion`/`@challenger`/`@baseline-*`, `6A`).

## 3. Experiment 이름 규칙

MLflow 실험은 연구 문제와 실행 유형으로 나눈다.
모델이나 데이터셋은 태그로 구분한다.

| 조회 대상 | MLflow 실험 또는 검색식 |
|---|---|
| 학습 | `person-detection/train` |
| 검증·최종 평가 | `person-detection/eval` |
| 기준선 학습 | 학습 실험에서 `tags.purpose = 'baseline'` |
| 모델과 데이터셋 | `tags.model = 'yolox-s' AND tags.dataset = 'person'` |
| 같은 데이터셋 이름의 다른 버전 | `dataset_hash`와 `split_hash` 태그 |

Hydra의 `experiment=baseline`은 학습 설정을 선택한다.
MLflow 실험 이름은 `tracking.experiment`에서 읽는다.
[학습 설정](../../../../configs/train/tracking/mlflow.yaml) · [평가 설정](../../../../configs/eval/evaluate.yaml)

> [!note] 갱신됨 (2026-12-11)
> [ADR-0009](../adr/adr-0009-experiment-classification-and-log-separation.md)에 따라 학습과 평가를 분리했다.
> 이전 `person-detection`의 실행 26건은 조회용이다.
> `person`과 `ped/aihub101/phase1`의 과거 기록도 원래 실험에서 찾는다.
> 로컬 기록은 서버를 켜도 자동 등록되지 않는다.

## 4. Run 이름 규칙

자동 실행명은 실행 번호와 모델 이름으로 시작한다.
학습은 변경 내용과 데이터셋을 덧붙인다.
추론과 평가는 데이터 버전, 분할, 작업 종류를 붙인다.
평가는 모델 역할도 표시한다. 변경 기법은 설정과 태그에 남긴다.
MLflow에 기록할 때는 실행 폴더 이름을 표시 이름으로 쓴다.

| 유형 | `outputs/runs/detect/` 아래 경로 예시 |
|---|---|
| 학습 | `train/run-002__yolox-s__finetuning-vanilla_finetune__all640/` |
| 스모크 학습 | `smoke/run-001__yolox-s__smoke/` |
| 단독 추론 | `eval/run-028__yolo9_p2-s-run003__all640-2split-v2__val__infer/` |
| 평가 | `eval/run-027__yolo9-s-pre__all640-2split-v2__val__eval-init/` |

- 단독 추론과 평가는 `eval/`의 번호를 공유한다.
- `.run-offset`이 있으면 그 값과 폴더 번호 중 큰 값의 다음부터 시작한다.
  이전 로컬 평가 26건은 정리했다. MLflow는 기존 기록을 보존한다.
- 999 다음은 `run-1000`이다.
- 학습에서 `name`을 지정하면 그 이름을 쓴다. 중복되면 `_2`, `_3`을 붙인다.
- 학습의 결과 루트는 `project`로 지정한다.
- 데이터셋 버전(`person-v2` 등)과 실행 번호는 별개다.
- 프로젝트 실행 ID와 MLflow 실행 ID는 `run.json`에서 확인한다.

[실행명 구성](experiment-classification-log-design.md#4-run-naming-convention) · [번호 배정](../../../../src/tracking/rundir.py) · [ADR-0011](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md)

### 재개

```bash
docker compose run --rm lab python scripts/train/run_training.py \
  resume="outputs/runs/detect/train/<중단된 실행의 폴더명>"
```

재개할 때는 실행 폴더만 지정한다.
저장된 설정과 해당 폴더의 `weights/last.pt`를 쓴다.
`run.json`의 `mlflow_run_id`로 같은 MLflow Run을 연다.
ID가 `null`이면 로컬에만 기록한다.
기존 실행 기록이 없거나 이동한 폴더는 재개를 거부한다.
[재개 설정 이력](../training/training-logging-design.md#재개-설정-이력)

## 5. 필수 기록 항목

### 5.1 Params와 Metrics

- 파라미터는 신규 학습 시작 시 LibreYOLO의 유효 설정에서 기록한다.
- 학습 지표는 에폭마다 기록한다. 예를 들면 `train/loss`, `lr/<그룹>`, `val/<지표>`, `time/epoch_seconds`가 있다.
  지표의 뜻은 [libreyolo-metrics](../../records/libreyolo/libreyolo-metrics.md)를 본다.
  스텝은 에폭 번호다.
- 재개 시 파라미터와 태그는 최초 값을 유지한다.
- 재개 시 같은 MLflow Run에 지표를 추가한다.
  지표가 체크포인트보다 더 진행됐다면 같은 에폭이 다시 기록될 수 있다.
  `run.json`의 `resumes[].start_epoch`에서 재개 경계를 확인한다.

`tracking=mlflow`이면 시스템 지표도 기본으로 수집한다.
기본값은 `tracking.log_system_metrics=true`다.
시스템 지표는 에폭별 학습 지표와 다르다.

| 구분 | 에폭별 학습 지표 | 시스템 지표 |
|---|---|---|
| 기록 주체 | LibreYOLO 로거 | MLflow 시스템 지표 모니터 |
| 기록 시점 | 에폭이 끝날 때 | 실행 중 10초마다 (MLflow 기본값) |
| 스텝 | 에폭 번호 | 수집 순번. 에폭 번호와 다르다 |
| 이름 예 | `train/loss`, `val/mAP50` | `system/cpu_utilization_percentage`, `system/gpu_0_utilization_percentage` |
| MLflow 화면 | Model metrics | System metrics |
| 로컬 파일 | `metrics.jsonl` | 없음 |
| MLflow 기록 끄기 | `tracking=none` | `tracking.log_system_metrics=false` |

- CPU·GPU 사용률과 메모리 사용량은 **System metrics**에서 확인한다.
- 값은 `lab` 컨테이너에서 보이는 장비의 사용량이다.
- `tracking.log_system_metrics=false`는 시스템 지표만 끈다. 학습 지표는 그대로 기록한다.
- 모델 성능은 학습 지표로 비교한다. 시스템 지표는 자원 사용량 확인에 쓴다.
- 재개는 최초 `config.yaml`의 값을 따른다.
  이 키가 없는 이전 실행은 MLflow 기본값을 따른다. 기본값에서는 수집하지 않는다.

근거는 `lab` 이미지의 MLflow 3.18.0 소스다(2026-12-07 확인).
[MLflow System Metrics](https://mlflow.org/docs/latest/ml/tracking/system-metrics/) · [시스템 지표 모니터 소스](https://github.com/mlflow/mlflow/blob/v3.18.0/mlflow/system_metrics/system_metrics_monitor.py) · [자체 로거](../../../../src/tracking/train.py)

### 5.2 필수 Tags

| tag | 값 예 | 출처 |
|---|---|---|
| `git_commit` | 학습 시점의 전체 Git SHA | `tracking.provenance` |
| `git_branch` | `refactor/hydra-config` | `tracking.provenance` |
| `git_dirty` | `true`, `false`, `unknown` | `tracking.provenance` |
| `dataset` | `person` | `tracking.provenance` (`metadata.yaml`의 `name`) |
| `dataset_source` | `101.교통문제_해결을_위한_CCTV_교통_데이터(시내도로)` | `tracking.provenance` (`metadata.yaml`의 `dataset_folder`) |
| `dataset_hash` | `a46ccda46855` (person), `unknown` (mini) | 가공 데이터 DVC 포인터의 `outs[0].md5` 앞 12자리 |
| `split_hash` | 분할 파일 SHA-256의 앞 12자리 | `tracking.provenance` |
| `model` | `yolox-s` | `scripts/train/run_training.py` (`model.id`) |
| `purpose` | `manual`(기본), `baseline` 등 | 학습 설정의 `purpose`. 스모크 학습은 로컬 전용이다 |
| `run_id` | 프로젝트 Run UUID | `run.json` |
| `run_dir` | `outputs/runs/detect/train/run-002__yolox-s__finetuning-vanilla_finetune__all640` | 저장소 루트 기준 실행 경로 |

- Git에 수정된 파일이 있어도 학습을 계속한다. `git_dirty=true`로 기록한다.
- Git 정보나 분할 해시를 읽을 수 없으면 해당 값은 `unknown`이다.
- `dataset_source`는 원본 폴더 이름을 그대로 쓴다. 원본이 여러 개면 `,`로 잇는다.
- DVC 포인터가 없으면 `dataset_hash`는 `unknown`이다.
- 평가 Run의 값은 7.2절, 확장 태그는 7.3절에 있다.

### 5.3 Artifacts

파일은 MLflow Run의 아티팩트 최상위에 올린다.
`tracking.log_artifacts=true`일 때 아래 규칙을 적용한다.
`log_artifacts`, `log_config`, `log_checkpoints`의 기본값은 `true`다.

| MLflow 파일 | 내용 | 신규 학습 | 재개 | 추가 조건 |
|---|---|---|---|---|
| `config.yaml` | 참조를 해석한 Hydra 설정 | Run 시작 | 최초 값 보존 | `tracking.log_config=true` |
| `config_diff.json` | 기준 실행과의 설정 차이 | 파일이 있을 때 | 최초 값 보존 | 확장 태그 사용 |
| `train_config.yaml` | LibreYOLO에 적용한 최초 설정 | Run 시작과 정상 종료 | 최초 값 보존 | 로컬 파일 존재 |
| `metrics.jsonl` | 종료 시점의 LibreYOLO 로컬 지표 | 정상 종료 | 정상 종료 | 로컬 파일 존재 |
| `best.pt` | 실행 폴더의 `weights/best.pt` | 정상 종료 | 정상 종료 | 파일 존재, `tracking.log_checkpoints=true` |

재개 후 업로드한 `metrics.jsonl`에는 이전 시도의 지표도 포함된다.
`best.pt`는 이전 시도에서 저장한 가중치일 수 있다.
LibreYOLO 기본 로거는 신규 학습 종료 시
`results.csv`와 `summary.json`도 파일이 있으면 올린다.
[학습 스크립트](../../../../scripts/train/run_training.py) · [자체 로거](../../../../src/tracking/train.py)

## 6. 연동 제약

- MLflow를 켠 신규 학습은 폴더 확보 전에 `/health`를 확인한다.
- 재개는 기존 MLflow Run ID가 있으면 서버 확인 후 Run을 조회한다.
- 각 요청의 대기 시간은 5초다. 재시도는 하지 않는다.
  실패하면 코드 `1`로 종료한다.
  신규 폴더를 만들거나 기존 실행 기록을 바꾸지 않는다.
- 학습 중 로거가 실패하면 로컬 학습은 계속된다.
  원인은 `execution.log`에서 확인한다.
- 데이터 로더 worker 시작 방식은 `forkserver`로 고정한다. (`fork` 시 학습 멈춤 방지)
- 태그와 아티팩트는 `TaggedMLflowLogger`에서 관리한다.
- callback에서 `mlflow.set_tags()`를 직접 호출하지 않는다.

## 7. 평가 Run

Phase 2 평가의 기록 규칙이다(2026-12-11 추가).
평가 조건과 지표 정의는 [evaluation-protocol](../evaluation/evaluation-protocol.md)에 있다.
[실험 분리 결정](../adr/adr-0009-experiment-classification-and-log-separation.md) · [실행명 결정](../adr/adr-0011-detect-output-hierarchy-and-run-naming.md)

### 7.1 Experiment와 이름

| 항목 | 규칙 |
|---|---|
| 기록 주체 | `scripts/eval/evaluate.py` (`tracking.eval`) |
| 실험 | `person-detection/eval` |
| 기본 결과 루트 | `outputs/runs/detect/eval/` |
| 실행 번호 | 학습 번호와 별도로 매긴다 |
| 표시 이름 | 새 평가 실행 폴더의 이름. 형식은 [4절](#4-run-이름-규칙) 참고 |

평가 실행 1건은 모델 1개, 분할 1개, 평가 조건 1세트다.
출처별 test 지표는 같은 실행의 예측으로 계산한다.
목적과 가설은 설명(7.4절)에 쓴다. 변경 내용은 태그(7.3절)에도 남긴다.

### 7.2 필수 Tags (평가 Run 값)

5.2절의 11개 태그를 평가 Run에도 붙인다.

| tag | 평가 Run 값 |
|---|---|
| `git_commit`, `git_branch`, `git_dirty` | 평가 실행 시점의 코드 상태 |
| `dataset`, `dataset_source`, `dataset_hash`, `split_hash` | 평가 데이터셋. 규칙은 5.2절과 같다 |
| `model` | `configs/train/model/` 이름. 예: `yolo9_p2-s` |
| `purpose` | `evaluation` |
| `run_id` | 평가 `run.json`의 `id` |
| `run_dir` | 실제 실행 경로. 기본값은 `outputs/runs/detect/eval/<실행명>`이다. 예측을 재사용하면 지정한 폴더를 쓴다 |

### 7.3 확장 Tags

기존 필수 태그 11개에 분류와 출처 정보를 추가한다.
아래 표는 주요 태그다. [전체 태그 정의](experiment-classification-log-design.md#51-tagging-schema)

| tag | 값 | 평가 Run | 신규 학습 Run (`extended_tags=true`) |
|---|---|---|---|
| `experiment.type` | `training`, `evaluation` | `evaluation` | `training` |
| `experiment.objective` | 실행 목적 | 기본 `baseline_eval` | 기본 `baseline_train` |
| `change.target` | [변경 대상 9종](../../../../src/tracking/schema.py) | 기본 `none` | 기본 `finetuning` |
| `change.scope` | 변경 범위 | 기본 `single` | 기본 `single` |
| `change.secondary_targets` | 추가 변경 대상 | 기본 `none` | 기본 `none` |
| `current_best.run_id` | 기준 모델의 실행 ID | 기본 `none` | 기본 `none` |
| `change.method` | 영문 소문자 snake_case. 예: `pretrained`, `vanilla_finetune` | 설정 값 | 설정 값(기본 `vanilla_finetune`) |
| `model.role` | `initial_baseline`, `finetuned`, `current_best`, `candidate` | 레지스트리의 역할 | 설정 값(기본 `candidate`) |
| `dataset.version` | `<dataset>@<dataset_hash>`. 예: `detect-person-all-640@1a2b3c4d5e6f` | 계산 | 계산 |
| `baseline.run_id` | 비교 기준 실행의 MLflow ID | 기본 `none` | 기본 `none` |
| `experiment.status` | `valid`, `invalid`, `failed` | 7.8절 | 시작 `valid`, 예외 종료 `failed` |
| `train.run_id` | 학습 실행의 MLflow ID | 기준 가중치는 `none`. 학습 기록의 ID가 없으면 `unknown` | `none` |

- MLflow tag 값은 문자열이다. 값이 없으면 `null` 대신 `none`을 쓴다.
- 점이 든 tag를 검색할 때는 이름을 백틱으로 감싼다.
  예: ``tags.`experiment.type` = 'evaluation' AND tags.`experiment.status` = 'valid'``
- 신규 학습 Run의 확장 태그는 `configs/train/tracking/mlflow.yaml`의 `extended_tags: true`로 켠다.
  [tracking.train](../../../../src/tracking/train.py)이 확장 태그를 만든다.
  [tracking.session](../../../../src/tracking/session.py)은 실패와 중단 시 로거의 `mark_failed`를 호출한다.
- 학습 중 예외가 나면 `experiment.status`를 `failed`로 갱신한다.
- Phase 2 이전의 학습 Run에는 확장 태그를 더하지 않는다. tag가 없으면 `experiment.type=training`으로 본다.

### 7.4 Description

`mlflow.note.content`에 Markdown으로 쓴다.

```markdown
## 목적
<무엇을 확인하려는 평가인가>

## 가설
<기대하는 결과. 없으면 "없음">

## 변경 사항
<비교 기준 대비 바뀐 것. 기준 평가는 "없음">

## 비교 기준
<baseline.run_id의 모델 ID와 평가 Run 이름>
```

- 내용은 평가 설정에서 받는다. 비어 있으면 평가를 시작하지 않는다.
- 나중에 덧붙일 때는 끝에 날짜와 함께 쓴다. 앞 내용은 지우지 않는다.

### 7.5 Params

| param | 내용 |
|---|---|
| `model.id` | 레지스트리 모델 ID. 예: `yolo9_p2-s.run-003.best` |
| `model.weights`, `model.weights_sha256` | 가중치 경로와 SHA-256 앞 12자리 |
| `model.class_map` | 예: `{0: 1}` |
| `model.train_run_dir` | 학습 실행 폴더. 사전 학습은 `none` |
| `eval.split`, `eval.annotation_file` | 평가 분할과 COCO 파일 |
| `inference.imgsz`, `inference.conf`, `inference.iou`, `inference.max_det`, `inference.batch` | 추론 조건 |
| `eval.conf_fixed`, `eval.iou_match` | 고정 기준값 |
| `eval.conf_sweep`, `eval.iou_sweep` | 스윕 범위. 예: `0.10:0.90:0.05` |
| `eval.metadata_build` | 메타데이터 `build.json`의 입력 해시. 없으면 `none` |
| `env.device`, `env.libreyolo`, `env.torch` | 추론 실행 환경. 평가 `run.json`의 값이다. 값이 없으면 `unknown` |

### 7.6 Metrics

이름은 `eval/<분할>/<지표>`다. 스텝은 0이다.

| 지표 | 예 |
|---|---|
| COCO | `eval/val/AP50-95`, `eval/val/AP50`, `eval/val/AP75`, `eval/val/AP_small`, `eval/val/AP_medium`, `eval/val/AR100` |
| 고정 기준값 | `eval/val/fixed/precision`, `eval/val/fixed/recall`, `eval/val/fixed/f1`, `eval/val/fixed/tp`, `eval/val/fixed/fp`, `eval/val/fixed/fn` |
| `best_conf` | `eval/val/best/conf`, `eval/val/best/f1`, `eval/val/best/precision`, `eval/val/best/recall` |
| 배경 이미지 | `eval/val/neg/fp_images`, `eval/val/neg/fp` |
| 지연 | `eval/latency/mean_ms`, `eval/latency/p95_ms` |
| 출처별 test | `eval/test-101/AP50-95`, `eval/test-110/fixed/recall` 등 |

- 학습 Run의 `val/<지표>`와 이름이 겹치지 않는다. 앞에 `eval/`이 붙는다.

### 7.7 Artifacts

평가가 성공하고 `tracking.log_artifacts=true`일 때의 규칙이다.
[평가 기록 코드](../../../../src/tracking/eval.py)에 따라 존재하는 파일만 올린다.

| 파일 | MLflow에 저장 |
|---|---|
| `config.yaml`, `config_diff.json`, `run.json`, `metrics.json`, `latency.json` | 예 |
| `confusion_matrix.csv`, `curves/`, `slices.csv`, `qualitative/cases.csv` | 예 |
| `per_image.csv`, `predictions.jsonl`, `matches.jsonl`, 정성 평가 이미지 | 로컬에만 저장 |

- 파일 형식: [eval-inference-architecture 5.3절](../evaluation/eval-inference-architecture.md#53-평가-실행-폴더)

### 7.8 실패·무효 Run

| 상태 | 조건 | MLflow Run 상태 | `experiment.status` |
|---|---|---|---|
| 성공 | 평가를 끝냈다 | `FINISHED` | `valid` |
| 실패 | 평가 중 예외가 났다 | `FAILED` | `failed` |
| 무효 | 사용자가 비교에서 빼기로 정했다 | 그대로 | `invalid` |

- 실패와 무효 Run은 지우지 않는다.
- 비교와 보고는 `experiment.status = 'valid'`인 Run만 쓴다.
- `invalid`로 바꾸는 것만 기존 평가 Run에 허용한 변경이다. 사용자가 정한다.
  이유를 Description 끝에 날짜와 함께 쓴다.
- 기존 Run의 지표, param, 다른 tag는 바꾸지 않는다.

### 7.9 학습 Run과 연결

| 방향 | 방법 |
|---|---|
| 평가 → 학습 | `train.run_id` tag, `model.train_run_dir` param |
| 평가 → 기준 평가 | `baseline.run_id` tag |
| 학습 → 평가 | ``tags.`train.run_id` = '<학습 MLflow Run ID>'``로 검색한다 |

- 학습 Run에는 평가 Run ID를 쓰지 않는다. 학습 Run을 바꾸지 않는다.

관련 페이지: [training-architecture](../training/training-architecture.md), [libreyolo-mlflow](../../records/libreyolo/libreyolo-mlflow.md), [eval-inference-architecture](../evaluation/eval-inference-architecture.md)
