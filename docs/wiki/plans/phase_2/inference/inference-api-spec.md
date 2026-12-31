---
type: plan
version: "0.1.2"
status: 진행
tags: [api, inference, design]
phase: [2]
sources: ["wiki/specs/tracking/mlflow-tracking-spec.md", "wiki/specs/evaluation/eval-inference-architecture.md", "wiki/plans/phase_2/evaluation/evaluation-spec.md", "wiki/plans/phase_1/baseline/baseline-spec.md", "wiki/GLOSSARY.md", "wiki/specs/data/dataset-identity.md"]
created: 2026-12-11
updated: 2026-12-31
---

# 추론 API 설계

외부 시스템은 이미지 한 장을 보내고 보행자 상자와 신뢰도를 받는다.
이 문서는 **구현 전 API 설계안(TASK-09)**이다.
현재 프로젝트에서 모델을 실행하려면 [기존 가중치 평가](../../../../../README.md#기존-가중치-평가)를 따른다.
서버 구현과 배포는 Phase 2 범위 밖이다.

> [!note] 갱신됨 (2026-12-20)
> 현재 [모델 내보내기](../../../../../scripts/export/export_model.py)는 추론용 `.pt`를 만든다.
> MLflow는 실험 추적과 모델 등록에 쓴다.
> MLflow Serving과 Jetson 변환은 보류했다.
> 아래 주소와 응답은 제안한 API의 예시다.

[이미지별 예측](../../../GLOSSARY.md#추론과-짝짓기) 1건에는 검출 결과가 0개 이상 들어간다.

- 요구사항: [evaluation-spec 2.8절](../evaluation/evaluation-spec.md#28-추론-api-task-09)
- 추론 엔진: [eval-inference-architecture](../../../specs/evaluation/eval-inference-architecture.md)

## 1. 범위

| 범위 안 | 범위 밖 |
|---|---|
| 이미지 1장 검출 요청과 응답 | 영상 스트림, 추적 |
| 모델 선택, 입력 검증, 오류 형식 | 인증, 사용자 관리 |
| 모델 적재와 종료 | 여러 모델 동시 서비스, 자동 확장 |
| 컨테이너 연동 방법 | 실제 배포, TensorRT·Orin Nano 최적화 |

- 배포 조건은 Orin Nano 1대가 카메라 1대를 맡는 것이다. [baseline-spec 4.2절](../../phase_1/baseline/baseline-spec.md#42-속도-orin-nano)
  그래서 프로세스 1개가 모델 1개를 적재한다.
- 분산 구조, 메시지 큐, 별도 모델 서버는 쓰지 않는다.

## 2. 계층

```mermaid
flowchart LR
    C[외부 시스템] -->|POST multipart/form-data| A[API 계층<br/>요청 검증, 오류 변환]
    A -->|JSON 응답| C
    A --> E[추론 엔진<br/>infer.models, infer.pipeline]
    E --> L[(LibreYOLO)]
    R[configs/eval/models.yaml] --> A
```

- API와 평가는 같은 [`infer` 패키지](../../../specs/evaluation/eval-inference-architecture.md#2-모듈)를 쓴다.
- API 계층은 엔진을 부른다. 엔진은 API 계층을 모른다.
- API framework는 API 계층에만 둔다. 후보는 FastAPI와 uvicorn이다.
  둘 다 `lab` 이미지에 있다(2026-12-11 확인, MLflow 의존성). 구현할 때 `pyproject.toml`에 직접 의존성으로 적는다.
- API 코드 위치 후보: `src/api/`(라우팅·검증), `scripts/api/serve.py`(설정 읽기·실행). 구현 Phase에서 정한다.

API 계층은 다음 인터페이스로 엔진을 호출하도록 제안한다.

| 함수 (제안) | 입력 | 출력 |
|---|---|---|
| `load(spec, device)` | 레지스트리 항목, 장치 | `Detector` |
| `Detector.predict(images, conf, iou, max_det)` | 디코딩한 이미지 목록(RGB 배열) | `ImagePrediction` 목록 |
| `Detector.model_id` | — | 적재한 모델 ID |

## 3. 엔드포인트

| 메서드 | 경로 | 뜻 |
|---|---|---|
| `GET` | `/v1/health` | 서버와 모델 상태 |
| `GET` | `/v1/models` | 레지스트리 모델 목록과 적재한 모델 |
| `POST` | `/v1/detect` | 이미지 1장 검출 |

- 프로토콜은 HTTP/1.1, 본문은 JSON(UTF-8)이다. 검출 요청만 `multipart/form-data`다.
- 경로 앞의 `v1`은 응답 형식 버전이다. 형식이 호환되지 않게 바뀌면 `v2`를 만든다.
  모델 ID와 [데이터셋 릴리스](../../../specs/data/dataset-identity.md#2-이름을-정하는-규칙)는 독립적으로 관리한다.

## 4. 검출 요청 `POST /v1/detect`

검출 요청은 `multipart/form-data`로 보낸다.
다음은 서버를 구현한 뒤 사용할 호출 예시다.
제안한 주소에서 `GET /v1/health`가 `ready`를 반환하고,
현재 폴더에 `frame.jpg`가 있다고 가정한다.

```bash
curl -sS -F 'image=@frame.jpg' -F 'conf=0.25' http://127.0.0.1:8000/v1/detect
```

`model_id`를 생략하면 서버에 적재한 모델을 쓴다.

| 필드 | 형식 | 필수 | 기본값 | 검증 |
|---|---|---|---|---|
| `image` | 파일 | 예 | — | JPEG 또는 PNG. 10 MB 이하. 한 변 4,096 px 이하 |
| `model_id` | 문자열 | 아니오 | 적재한 모델 | 레지스트리에 있고 적재돼 있어야 한다 |
| `conf` | 실수 | 아니오 | 0.25 | 0 이상 1 이하 |
| `iou` | 실수 | 아니오 | 0.45 | 0 초과 1 이하 |
| `max_det` | 정수 | 아니오 | 300 | 1 이상 300 이하 |

- 한 변 4,096 px는 110 원본(3840×2160)을 받으려는 값이다.
- 기본 `conf`, `iou`는 LibreYOLO `predict` 기본값이다. 평가 조건(`conf` 0.001, `iou` 0.6)과 다르다.
  운영 기준값은 평가 결과(`best_conf`)를 보고 정한다.

## 5. 검출 응답

요청을 처리하면 HTTP 200과 다음 형식의 JSON을 반환한다.

```json
{"schema_version": 1,
 "request_id": "6f1c...",
 "model_id": "yolo9_p2-s.04c4875f.best",
 "image": {"width": 1920, "height": 1080},
 "detections": [{"category_id": 1, "category_name": "person", "bbox": [812.4, 401.0, 22.5, 61.3], "score": 0.83}],
 "latency_ms": {"inference": 7.4, "total": 9.1}}
```

| 필드 | 뜻 |
|---|---|
| `category_id`, `category_name` | 모델의 클래스 번호 0을 COCO 범주 ID 1과 이름 `person`으로 반환 |
| `bbox` | COCO `[x_min, y_min, w, h]`. 요청 이미지의 왼쪽 위를 원점으로 한 픽셀 좌표 |
| `score` | 개별 검출 결과의 신뢰도 |
| `latency_ms.inference` | 모델 호출 시간 |
| `latency_ms.total` | 요청을 받은 뒤 응답을 만들 때까지의 시간 |

- `detections`는 `score` 내림차순으로 정렬한다.
- 검출 결과가 없으면 `"detections": []`를 반환한다.
- 모델 입력 크기로 줄이고 다시 원래 좌표로 되돌리는 일은 엔진이 한다.

## 6. 오류

모델이 아무것도 검출하지 않으면 HTTP 200과 빈 `detections` 목록을 받는다.
이미지를 읽을 수 없을 때는 HTTP 400과 다음 응답을 받는다.

```json
{"error": {"code": "invalid_image", "message": "이미지를 읽을 수 없습니다.", "request_id": "6f1c..."}}
```

| HTTP | `code` | 조건 |
|---|---|---|
| 400 | `invalid_image` | 이미지를 디코딩하지 못했다 |
| 404 | `model_not_found` | `model_id`가 레지스트리에 없다 |
| 409 | `model_not_loaded` | `model_id`가 레지스트리에 있지만 적재한 모델이 아니다 |
| 413 | `payload_too_large` | 파일이 10 MB를 넘는다 |
| 415 | `unsupported_media_type` | JPEG, PNG가 아니다 |
| 422 | `invalid_parameter` | `conf`, `iou`, `max_det`, 이미지 크기가 범위 밖이다 |
| 500 | `inference_error` | 추론 중 예외가 났다 |
| 503 | `model_unavailable` | 모델을 적재하는 중이거나 적재에 실패했다 |

- 404를 받으면 `GET /v1/models`에서 모델 ID를 확인한다.
- 409를 받으면 현재 적재한 모델을 확인한다. v1은 요청으로 모델을 교체할 수 없다.
- 503을 받으면 `GET /v1/health`로 적재 중인지 실패했는지 확인한다.
- 500을 조사할 때는 `request_id`로 서버 로그를 찾는다.
  응답에는 내부 경로나 스택을 넣지 않는다.

## 7. 모델 수명

1. 시작할 때 설정의 `model_id` 1개를 레지스트리에서 찾는다.
2. 가중치 해시를 확인하고 적재한다. 다르면 시작하지 않는다.
3. 빈 이미지로 10회 warmup한다.
4. warmup이 끝나면 `/v1/health`가 `ready`를 돌려준다. 그 전에는 `503`이다.
5. SIGTERM을 받으면 새 요청을 받지 않는다. 처리 중인 요청을 끝내고 멈춘다.

- 실행 중 모델 교체는 v1에 없다. 모델을 바꾸려면 다시 시작한다.
- 요청은 차례로 처리한다. GPU 1장에서 모델 1개를 쓴다.

`GET /v1/health` 응답:

```json
{"status": "ready", "model_id": "yolo9_p2-s.04c4875f.best", "device": "cuda:0"}
```

- `status` 값: `loading`, `ready`, `error`.

## 8. 컨테이너 연동

| 항목 | 설계 |
|---|---|
| 이미지 | `lab` 이미지를 쓴다. 새 이미지를 만들지 않는다 |
| 서비스 | `docker/compose.yaml`에 `api` 서비스를 더한다(구현 Phase) |
| 포트 | `127.0.0.1:8000`. 원격 접근은 SSH 포트 포워딩. MLflow와 같은 방식이다 |
| 가중치 | `weights/`, `outputs/workspace/`를 읽기 전용으로 연결한다 |
| GPU | `lab`과 같은 방식으로 할당한다 |
| 설정 | `configs/api/` 후보. `model_id`, 기본 `conf`·`iou`, 크기 제한 |

## 9. 열린 항목

- [ ] API framework 확정 (후보: FastAPI)
- [ ] 운영 기본 `conf`: 평가의 `best_conf`를 쓸지
- [ ] Orin Nano 배포 형식(TensorRT 등)과 엔진 인터페이스의 관계. Phase 2 범위 밖이다
