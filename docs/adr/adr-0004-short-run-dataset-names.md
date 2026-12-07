---
type: adr
version: "0.1.0"
status: 대체됨
superseded_by: adr-0005-processed-dataset-names.md
tags: [training, logging, run-naming, dataset-naming, mlflow]
sources: ["wiki/requirements/mlflow-tracking-spec.md", "wiki/phase_1/analyses/training-logging-design.md", "adr/adr-0003-training-run-naming.md"]
created: 2026-12-06
updated: 2026-12-07
---

# ADR-0004 짧은 실행·데이터셋 이름과 출처 태그

## 상태

2026-12-06 승인. [ADR-0003](adr-0003-training-run-naming.md)을 대체했다.
2026-12-07에 [ADR-0005](adr-0005-processed-dataset-names.md)가 데이터셋 이름을 변경하고 실행·추적 규칙을 승계했다.

## 맥락

- 지금 이름에는 출처 번호, 대상 줄임말, 프로젝트 단계가 섞여 있다.
  - 데이터셋: `aihub101-ped-v2`
  - 실행 폴더: `yolox-s_aihub101-ped-v2`
  - MLflow experiment: `ped/aihub101/phase1`
- `101`은 AI Hub 배포 폴더 번호다. 이름만으로 내용을 알 수 없다.
- `ped`는 클래스 이름 `person`과 다르다.
- `phase1`은 프로젝트 구성 단계다. 학습 단계가 아니다.
  학습 목적은 이미 `purpose` 태그(`smoke`, `baseline`, `manual`)로 구분한다.
- 데이터셋 버전과 반복 실행 접미사가 겹친다. 예: `yolox-s_aihub101-ped-v2-v2`.
- 모델, 데이터셋, 출처는 `run.json`, `config.yaml`, MLflow 태그에 이미 남는다.
- MLflow와 W&B도 이름보다 기록(이름, 해시, 출처)으로 데이터셋을 식별한다.
  [MLflow Dataset Tracking](https://mlflow.org/docs/latest/ml/dataset/) · [W&B Artifacts](https://docs.wandb.ai/_print/guides/artifacts)

## 선택지

| 선택지 | 장점 | 단점 |
|---|---|---|
| 현행 유지 | 바꿀 것이 없다. | 위 문제가 남는다. |
| 내용 서술형 이름. 예: `cctv-urban-person-v3`, `yolox-s_cctv-urban-person-v3` | 이름만으로 내용을 안다. | 이름이 길다. 장소·도메인 단어 규칙을 따로 관리한다. |
| 짧은 이름. 버전과 관리 번호만 넣는다. 나머지는 태그와 기록에 남긴다 | 이름이 짧고 겹치지 않는다. | 폴더 이름만으로 모델과 데이터를 알 수 없다. |

## 결정

프로젝트 사용자는 2026-12-06에 짧은 이름을 선택했다.

| 대상 | 형식 | 예 |
|---|---|---|
| 데이터셋 | `person-v<번호>` | `person-v3` |
| 축소본 | `person-v<번호>-mini` | `person-v3-mini` |
| MLflow experiment | `person` | `person` |
| 기본 실행 폴더 | `outputs/runs/<task>/run-<번호 3자리>/` | `outputs/runs/detect/run-001/` |

- 데이터셋 구성이 바뀌면 버전을 올린다. 새 이름은 `v3`부터 쓴다.
- 실행 번호는 결과 루트의 `run-<번호>` 중 가장 큰 값에 1을 더한다.
  999를 넘으면 자릿수를 늘린다. 예: `run-1000`.
- 사용자 지정 이름이 겹치면 `_2`, `_3`을 붙인다.
- MLflow 태그에 데이터셋 기준을 남긴다.
  - `dataset_source`: 원본 폴더 이름 그대로. 여러 개면 `,`로 잇는다.
  - `dataset_hash`: 가공 데이터 DVC md5 앞 12자리.

## 결과

- 이름이 짧다. 데이터셋 버전과 실행 번호가 섞이지 않는다.
- 폴더 이름만으로 모델과 데이터를 알 수 없다.
  MLflow 태그, `run.json`, `config.yaml`에서 확인한다.
- 기존 `aihub101-ped-v1`, `aihub101-ped-v2`, `aihub101-ped-mini`와 DVC 기록은 그대로 둔다.
- 기존 실행 폴더와 `ped/aihub101/phase1` experiment의 Run은 그대로 둔다.
- 해야 할 일:
  1. `configs/train/tracking/mlflow.yaml`의 experiment를 바꾼다.
  2. `configs/train/train.yaml`, `src/training/rundir.py`에 실행 번호 규칙을 넣는다.
  3. `src/training/provenance.py`에 `dataset_source`, `dataset_hash` 태그를 넣는다.
  4. `person-v3`를 만든 뒤 `configs/train/experiment/*.yaml`의 `data`를 바꾼다.

## 관련

- 대체: [ADR-0003 학습 실행 폴더 명명 규칙](adr-0003-training-run-naming.md)
- [MLflow 기록 규격](../wiki/requirements/mlflow-tracking-spec.md)
- [학습 실행 기록 설계](../wiki/phase_1/analyses/training-logging-design.md#학습-결과-폴더-이름)
