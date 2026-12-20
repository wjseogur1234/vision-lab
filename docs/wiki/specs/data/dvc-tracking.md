---
type: spec
version: "0.0.0-draft.25"
tags: [dvc, data-versioning, dataset, weights]
phase: [0]
sources: ["wiki/specs/training/training-logging-design.md", "wiki/specs/adr/adr-0004-short-run-dataset-names.md", "wiki/specs/adr/adr-0007-video-frames-image-root.md", "wiki/specs/adr/adr-0008-resized-ssd-training-copy.md", "wiki/GLOSSARY.md"]
created: 2026-12-05
updated: 2026-12-20
---

# DVC — 가공 데이터와 가중치 추적

DVC는 큰 파일의 버전을 관리한다.
git에는 파일 대신 `.dvc` 포인터만 올린다.
포인터에는 파일의 md5 해시와 크기가 있다.

> [!note] 근거
> 2026-12-05에 기존 포인터와 `uv.lock`을 확인했다.
> 2026-12-06에 `person-v3` 포인터 두 개를 등록했다.
> 2026-12-04에 DVC를 도입했다.
> 2026-12-07에 `detect-person-all` 관련 포인터 3개를 등록했다.
> 2026-12-10에 `detect-person-all-640` 포인터 2개(`data/processed/`, `configs/data/`)를 확인해 반영했다.

## 1. 추적 대상

[`-mini` 표본과 `-640` 해상도 축소본](../../GLOSSARY.md#가공-데이터셋)을 구분한다.
표본은 이미지 수를 줄인다. 해상도 축소본은 모든 이미지를 유지한다.

기준 가중치의 파일 크기는 각 포인터의 `outs.size`에서 확인한다. 단위는 바이트다.

| 가중치 포인터 | 대상 |
|---|---|
| [yolox-s.pt.dvc](../../../../weights/pretrained/yolox-s.pt.dvc) | `yolox-s` 기준 가중치 |
| [yolo9-s.pt.dvc](../../../../weights/pretrained/yolo9-s.pt.dvc) | `yolo9-s` 기준 가중치. `yolo9_p2-s`가 옮겨 받는다 |
| [dfine-s.pt.dvc](../../../../weights/pretrained/dfine-s.pt.dvc) | `dfine-s` 기준 가중치 |
| [rfdetr-s.pt.dvc](../../../../weights/pretrained/rfdetr-s.pt.dvc) | `rfdetr-s` 기준 가중치 |

`weights/finetuned-50ep/`에는 50에폭 학습을 마친 시점의 `last.pt`를 둔다(2026-12-13).
P2의 학습 원본은 v1의 `yolo9-s.pt`다.
[0에폭 P2의 이력](../../records/experiments/baseline-evaluation-report.md#v1에서-제외한-p2-가중치-기록)은 평가 보고서에 남겼다.
각 v2 포인터는 원본 클래스, 학습 설정, 클래스 대응과 검출 헤드 정보를 담는다.
체크포인트의 `epoch=49`는 0부터 센 50번째 에폭이다.
D-FINE의 `class_0`은 학습 데이터의 `person`이다.
RF-DETR은 클래스가 1종이고 분류층 출력 차원은 2다.
optimizer와 EMA 상태가 들어 있어서 v1보다 크다.
포인터의 `meta.source`에 원본 학습 UUID와 경로, 원본 SHA-256, epoch를 적었다.
평가 레지스트리는 첫 50에폭 구간의 최고점 파일을 사용한다. 종료본의 실제 위치는 `meta.source.preserved_path`에 기록한다.
버전 폴더 구성과 등록 절차는 [기준 가중치 지침](../../../../weights/AGENTS.md)을 따른다.

| 종료본 포인터 | 원본 학습 실행 | 모델 ID |
|---|---|---|
| [yolox-s.pt.dvc](../../../../weights/finetuned-50ep/yolox-s.pt.dvc) | ac01bdb4 | `yolox-s.ac01bdb4.e50` |
| [yolo9_p2-s.pt.dvc](../../../../weights/finetuned-50ep/yolo9_p2-s.pt.dvc) | 04c4875f | `yolo9_p2-s.04c4875f.e50` |
| [yolo9-s.pt.dvc](../../../../weights/finetuned-50ep/yolo9-s.pt.dvc) | 063b4606 | `yolo9-s.063b4606.e50` |
| [dfine-s.pt.dvc](../../../../weights/finetuned-50ep/dfine-s.pt.dvc) | 7670b377 | `dfine-s.7670b377.e50` |
| [rfdetr-s.pt.dvc](../../../../weights/finetuned-50ep/rfdetr-s.pt.dvc) | a36bda31 | `rfdetr-s.a36bda31.e50` |

| 포인터 파일 | 대상 | 크기 |
|---|---|---|
| `data/processed/person.dvc` | 기준 데이터셋. 파일 6개 | 99,248,910 B |
| `configs/data/person.yaml.dvc` | 기준 데이터셋 YAML | 284 B |
| `data/processed/aihub101-ped.dvc` | AI Hub 101 가공 데이터. 파일 6개 | 99,248,980 B |
| `configs/data/aihub101-ped.yaml.dvc` | AI Hub 101 데이터셋 YAML | 290 B |
| `data/processed/detect-person-all.dvc` | 101·110 혼합 데이터셋. 파일 8개. `images/` 링크는 빠진다 | 137,893,863 B |
| `configs/data/detect-person-all.yaml.dvc` | 혼합 데이터셋 YAML | 388 B |
| `data/processed/aihub110-frames.dvc` | 110 MP4 추출 프레임. 파일 3,382개 | 7,709,053,236 B (약 7.2 GiB) |
| `data/processed/detect-person-all-640.dvc` | SSD 640 해상도 축소본. 파일 100,287개 ([ADR-0008](../adr/adr-0008-resized-ssd-training-copy.md)) | 11,313,392,425 B (약 10.5 GiB) |
| `configs/data/detect-person-all-640.yaml.dvc` | 640 해상도 축소본 YAML | 408 B |

- 각 가공 폴더의 파일 6개는 COCO JSON 3개, `manifest.csv`, `issues.csv`, `metadata.yaml`이다.
- `detect-person-all`은 출처별 test JSON 2개가 더 있어 8개다.
- `detect-person-all-640`은 위 8개에 축소 이미지 100,279장을 더해 100,287개다.

추적 여부 기준은 다음과 같다.

| 구분 | 추적 여부 | 이유 |
|---|---|---|
| 전체 가공 데이터셋·YAML·110 추출 프레임 | 추적한다 | 학습 재현의 기준 데이터다 |
| 위 표의 기준 가중치 9개 (사전학습 4개, 50에폭 종료본 5개) | 추적한다 | 사전학습본은 학습 시작과 비교 평가에 쓴다. 종료본은 50에폭 학습 시점의 보관본이다 |
| 원본 이미지(`RAW_DATA_DIR`) | 제외한다 | 읽기 전용 원본이다. 심볼릭 링크로만 연결한다 |
| 표본 데이터셋(`person-mini`, `detect-person-all-mini`) | 제외한다 | 동작 확인용이라 언제든 다시 만든다 |
| 나머지 후보 가중치 2개(`yolox-m.pt`, `yolo9-t.pt`) | 제외한다 | 없으면 LibreYOLO가 공식 가중치를 자동 내려받는다 |

- 캐시는 복사 방식이다. ext4라 reflink를 쓰지 못한다.
  추출 프레임을 등록하자 `.dvc/cache`가 164 MB에서 7.5 GB로 늘었다.
  `detect-person-all-640`까지 포함하면 캐시 용량이 더 커진다.

### 1.1 폴더 링크 처리 (2026-12-07 확인)

`detect-person-all/images/`에는 원본과 추출 폴더로 가는 폴더 링크가 있다. [ADR-0007](../adr/adr-0007-video-frames-image-root.md)

- DVC 3.67.1은 추적 폴더 안의 폴더 링크를 따라가지 않는다.
- 링크는 해시와 파일 수에 들어가지 않는다. 작업 폴더에는 그대로 남는다.
- 링크 대상 원본은 바뀌지 않는다. inode와 권한이 그대로였다.
- 링크가 끊겨 있으면 `dvc add`가 실패한다(`No such file or directory`).
- `dvc checkout`으로 복원하면 `images/` 링크는 생기지 않는다.
  복원한 뒤에는 링크를 다시 만들어야 한다. 지금은 `build_coco.py`만 링크를 만든다.

확인 방법은 다음과 같다.

1. `lab`의 임시 폴더에 작은 복제본을 만들었다. 원본 폴더 2개와 추출 폴더 1개를 링크로 걸었다.
2. 복제본에 `dvc add`를 실행했다. 포인터에는 링크가 아닌 파일 1개만 들어갔다.
3. 실제 `detect-person-all`에도 실행했다. 7초 걸렸다. 포인터의 파일 수는 8개다.

## 2분할 v2

혼합과 110 전용의 640 해상도 검증셋을 각각 DVC로 추적한다.
각 포인터에는 COCO JSON 두 개와 manifest, issues, exclusions, metadata, splits가 포함된다.
공유 이미지가 있는 원본 가공본을 함께 복원해야 한다.

| 가공본 | DVC 디렉터리 MD5 앞 12자 | 파일 수 | 이미지 위치 |
|---|---|---:|---|
| [혼합 v2](../../../../data/processed/detect-person-all-640-2split-v2.dvc) | `331af71b4754` | 7 | [혼합 원본](../../../../data/processed/detect-person-all-640.dvc) |
| [110 v2](../../../../data/processed/detect-person-110-100k-640-2split-v2.dvc) | `f07edd010e15` | 7 | [110 원본](../../../../data/processed/detect-person-110-100k-640.dvc) |

학습 YAML은 [혼합](../../../../configs/data/detect-person-all-640-2split-v2.yaml.dvc)과
[110](../../../../configs/data/detect-person-110-100k-640-2split-v2.yaml.dvc)의 포인터에서 복원한다.
두 데이터셋의 라벨과 분할이 바뀌면 해당 포인터와 YAML을 함께 갱신한다.
변경 전의 SHA-256 요약값과 DVC MD5는 계산 대상이 다르다.

현재 프로젝트에 DVC 원격 저장소가 없다. 아래 명령은 DVC 캐시가 있는 별도 복구 환경에서 실행한다.
`images` 링크가 없는 경우에만 새로 연결한다. 기존 링크와 원본은 유지한다.

```bash
docker compose run --rm lab bash -eu -c '
for base in detect-person-all-640 detect-person-110-100k-640; do
  dir="data/processed/$base-2split-v2"
  dvc checkout "data/processed/$base.dvc" "$dir.dvc" "configs/data/$base-2split-v2.yaml.dvc"
  if [ ! -e "$dir/images" ] && [ ! -L "$dir/images" ]; then
    ln -s "../$base/images" "$dir/images"
  fi
  test -d "$dir/images"
done'
```

## 2. 명령

모든 명령은 `lab`에서 실행한다. `dvc`는 `dev` 그룹에 있다(`uv.lock` 기준 3.67.1).

```bash
docker compose run --rm lab dvc status                      # 작업 폴더와 포인터 비교
docker compose run --rm lab dvc add weights/pretrained/yolox-s.pt  # 파일을 바꾼 뒤 포인터 갱신
```

- 추적 파일을 바꾸면 `dvc add`를 다시 실행한다.
- 그다음 바뀐 `.dvc` 파일을 git에 커밋한다.
- 원격 저장소를 정하면 `dvc push`로 올리고 `dvc pull`로 복원한다.

## 3. 현재 상태

- 저장소에 공유된 원격 설정이 없다.
- 2026-12-06에 `lab`에서 `dvc remote list`를 실행했다. 결과는 0개였다.
- 새 기준 데이터의 작업 폴더와 포인터 일치를 확인했다. 원격 복원은 검증하지 않았다.
- 2026-12-07에 혼합 데이터셋 포인터 3개를 등록했다. `dvc status` 결과는 `Data and pipelines are up to date.`다.

## 4. 학습 기록과의 연결

학습 기록은 가공 데이터 포인터의 md5를 MLflow 태그로 남긴다.

- 태그 이름은 `dataset_hash`다. 값은 `data/processed/<데이터셋>.dvc`의 md5 앞 12자리다.
- 포인터가 없으면 값은 `unknown`이다. 학습은 계속한다.
- `person`의 태그는 `a46ccda46855`다. `person-mini`는 `unknown`이다.
- `detect-person-all`의 태그는 `b7dd7637b8be`다. `detect-person-all-mini`는 `unknown`이다.
- `detect-person-all-640`의 태그는 `8ed478d6be04`다.
  폴더 이름을 바꾸면서 `metadata.yaml`의 `name`을 갱신했다. 이전 실행에는 당시 해시가 남는다.
  [필수 태그](../tracking/mlflow-tracking-spec.md#52-필수-tags)

입력별 포인터와 일치 상태 기록은 후속 범위다.
DVC 입력이 일치하지 않아도 학습은 계속한다.
([training-logging-design 후속 범위](../training/training-logging-design.md#후속-범위))

## 5. 정해야 할 것

- [ ] DVC 원격 저장소의 위치.
- [ ] 현재 제외한 표본 데이터셋과 나머지 후보 가중치 2개를 추적할지.
- [x] `detect-person-all/images/` 링크 처리. DVC는 링크를 따라가지 않는다(1.1절).
- [ ] DVC로 복원한 뒤 `images/` 링크를 다시 만드는 방법.

관련 페이지: [dataset-split-plan](../../plans/phase_0/data/dataset-split-plan.md), [overview](../../overview.md)
