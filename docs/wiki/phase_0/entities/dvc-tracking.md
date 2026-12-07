---
type: entity
version: "0.0.0-draft.6"
tags: [dvc, data-versioning, dataset, weights]
sources: ["wiki/phase_1/analyses/training-logging-design.md", "adr/adr-0004-short-run-dataset-names.md", "adr/adr-0007-video-frames-image-root.md"]
created: 2026-12-05
updated: 2026-12-07
---

# DVC — 가공 데이터와 가중치 추적

DVC는 큰 파일의 버전을 관리한다.
git에는 파일 대신 `.dvc` 포인터만 올린다.
포인터에는 파일의 md5 해시와 크기가 있다.

> [!note] 근거
> 2026-12-05에 기존 포인터와 `uv.lock`을 확인했다.
> 2026-12-06에 `person-v3` 포인터 두 개를 등록했다.
> 도입 커밋은 `d148afc`(2026-12-04)다.

## 1. 추적 대상

| 포인터 파일 | 대상 | 크기 |
|---|---|---|
| `data/processed/person.dvc` | 기준 데이터셋. 파일 6개 | 99,248,910 B |
| `configs/data/person.yaml.dvc` | 기준 데이터셋 YAML | 284 B |
| `data/processed/aihub101-ped.dvc` | AI Hub 101 가공 데이터. 파일 6개 | 99,248,980 B |
| `configs/data/aihub101-ped.yaml.dvc` | AI Hub 101 데이터셋 YAML | 290 B |
| `weights/LibreYOLOXs.pt.dvc` | `yolox-s` 초기 가중치 | 72,083,203 B (약 69 MiB) |

- 각 가공 폴더의 파일 6개는 COCO JSON 3개, `manifest.csv`, `issues.csv`, `metadata.yaml`이다.
- 원본 이미지(`RAW_DATA_DIR`)는 추적하지 않는다. 읽기 전용 원본이다.
- `mini` 데이터셋은 추적하지 않는다.
- `yolox-s` 외의 가중치 5개는 추적하지 않는다. 없으면 LibreYOLO가 내려받는다.

> [!note] 갱신됨 (2026-12-07)
> `detect-person-all`, `detect-person-all-mini`, `aihub110-frames`는 아직 추적하지 않는다.
> `detect-person-all/images/`에는 원본과 추출 폴더로 가는 폴더 링크가 있다. [ADR-0007](../../../adr/adr-0007-video-frames-image-root.md)
> `dvc add`가 이 링크를 어떻게 다루는지 확인하지 않았다.
> 링크를 따라가면 원본 수백 GiB를 해시할 수 있다.

## 2. 명령

모든 명령은 `lab`에서 실행한다. `dvc`는 `dev` 그룹에 있다(`uv.lock` 기준 3.67.1).

```bash
docker compose run --rm lab dvc status                      # 작업 폴더와 포인터 비교
docker compose run --rm lab dvc add weights/LibreYOLOXs.pt  # 파일을 바꾼 뒤 포인터 갱신
```

- 추적 파일을 바꾸면 `dvc add`를 다시 실행한다.
- 그다음 바뀐 `.dvc` 파일을 git에 커밋한다.
- 원격 저장소를 정하면 `dvc push`로 올리고 `dvc pull`로 복원한다.

## 3. 현재 상태

- 저장소에 공유된 원격 설정이 없다.
- 2026-12-06에 `lab`에서 `dvc remote list`를 실행했다. 결과는 0개였다.
- 새 기준 데이터의 작업 폴더와 포인터 일치를 확인했다. 원격 복원은 검증하지 않았다.

## 4. 학습 기록과의 연결

학습 기록은 가공 데이터 포인터의 md5를 MLflow 태그로 남긴다.

- 태그 이름은 `dataset_hash`다. 값은 `data/processed/<데이터셋>.dvc`의 md5 앞 12자리다.
- 포인터가 없으면 값은 `unknown`이다. 학습은 계속한다.
- `person`의 태그는 `a46ccda46855`다. `person-mini`는 `unknown`이다.
  폴더 이름을 바꾸면서 `metadata.yaml`의 `name`을 갱신했다. 이전 실행에는 당시 해시가 남는다.
  [필수 태그](../../requirements/mlflow-tracking-spec.md#52-필수-tags)

입력별 포인터와 일치 상태 기록은 후속 범위다.
DVC 입력이 일치하지 않아도 학습은 계속한다.
([training-logging-design 후속 범위](../../phase_1/analyses/training-logging-design.md#후속-범위))

## 5. 정해야 할 것

- [ ] DVC 원격 저장소의 위치.
- [ ] `mini` 데이터셋과 다른 모델 가중치를 추적할지.
- [ ] `detect-person-all/images/` 링크 처리. 확인한 뒤 `detect-person-all`, `aihub110-frames`, 학습용 YAML을 추적한다.

관련 페이지: [dataset-split-plan](../analyses/dataset-split-plan.md), [overview](../../overview.md)
