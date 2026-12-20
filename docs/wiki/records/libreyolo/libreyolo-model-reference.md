---
type: record
version: "0.2.2"
tags: [libreyolo, object-detection]
phase: [1]
sources: []
raw: null  # 공식 웹 문서를 사용한다. 원문 주소는 url에 기록한다.
authors: LibreYOLO Team
year: 2026
url: https://www.libreyolo.com/docs/models
created: 2026-11-19
updated: 2026-12-21
---

# LibreYOLO 공식 모델 목록

프로젝트에서 학습할 모델은 [Phase 1 설정 모델](libreyolo-models.md#phase-1-설정-모델)에서 고른다.
라이브러리의 지원 범위와 프로젝트가 확인한 범위를 아래에서 대조한다.

| 확인할 내용 | LibreYOLO 자료 | 프로젝트 기록 |
|---|---|---|
| 모델 계열과 가중치 | [공식 모델 목록](https://www.libreyolo.com/docs/models) | [P2 가중치 준비](libreyolo-models.md#yolo9_p2-s-가중치-옮겨-받기) |
| 학습 인수와 데이터 | [학습 가이드](https://www.libreyolo.com/docs/train) | [모델별 검출 형식](libreyolo-models.md#모델별-검출-데이터-형식) |
| 작업별 라벨과 YAML | [데이터 형식](https://www.libreyolo.com/docs/reference/dataset-formats) | [데이터셋 YAML](libreyolo-dataset-formats.md#공통-yaml) |
| 실험 로거와 콜백 | [Experiment loggers](https://www.libreyolo.com/docs/train/loggers) | [MLflow 연동 조사](libreyolo-mlflow.md) |

## 조사한 배포 버전

- 1.8.0은 2026-11-15에 배포됐다. [PyPI 1.8.0](https://pypi.org/project/libreyolo/1.8.0/)
- 이전 설정의 최소 버전에도 YOLOv9 학습 예제가 있다. [PyPI 1.7.4](https://pypi.org/project/libreyolo/1.7.4/)
