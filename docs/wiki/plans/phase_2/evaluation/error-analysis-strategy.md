---
type: plan
version: "0.1.0"
status: 대기
tags: [error-analysis, qualitative, improvement-strategy, person-detection]
phase: [2]
sources: ["wiki/plans/phase_2/roadmap/phase2-plan.md", "wiki/records/experiments/baseline-evaluation-report.md", "wiki/specs/evaluation/evaluation-protocol.md", "wiki/specs/data/metadata-schema.md", "wiki/records/experiments/baseline-comparison-e50.md", "wiki/GLOSSARY.md", "wiki/records/experiments/detection-v2-results.md"]
created: 2026-12-11
updated: 2026-12-24
---

# Phase 2 오류 분석 및 성능 개선 전략

> [!note] 갱신됨 (2026-12-24)
> 1절의 수치와 2절의 관찰은 **기존 3분할**의 `detect-person-all-640`에서 얻었다.
> 당시의 예측·비교 파일은 삭제했다. 번호는 보고서에서만 대조한다.
> [v2 정량 분석](../../../records/experiments/detection-v2-results.md#출처와-밀집도)에서 5종 모두 10명 이상 장면의 재현율이 가장 낮았다.
> 미검출 건수는 2~9명 장면에서 가장 많았다.
> 두 구간을 따로 뽑아 정답 상자와 예측을 대조한다.
> 제안한 개선 폭은 목표값이다. 후속 학습은 아직 시작하지 않았다.

Phase 3 전에 어떤 개선 실험을 할지 정한다.
이 단계에서는 새로 학습하거나 라벨을 고치지 않는다.

1. [평가 보고서](../../../records/experiments/baseline-evaluation-report.md)에서 기존 관찰의 분할과 가중치를 찾는다.
2. 같은 [평가 조건](../../../specs/evaluation/evaluation-protocol.md)에서 v2의 오류 수와 표본 수를 확인한다.
3. [메타데이터](../../../specs/data/metadata-schema.md)로 장면을 좁힌 뒤 이미지와 정답을 대조한다.
4. 반복해서 확인한 문제만 후속 실험의 가설로 삼는다.

## 1. 정성 분석 요약 (val 육안 검증 사례)

검증 이미지에서 다음 세 가중치의 [검출 결과](../../../GLOSSARY.md#추론과-짝짓기)를 확인했다.

- 평가 `run-002`는 `yolo9_p2-s.04c4875f.best`를 썼다.
- 평가 `run-010`은 `dfine-s.7670b377.best`를 썼다.
- 평가 `run-001`은 `yolo9-s.pretrained`를 썼다.

표의 실행 번호와 파일명은 검토 당시 기록이다.
원인 분류는 [eval-inference-architecture 5.3절](../../../specs/evaluation/eval-inference-architecture.md#53-평가-실행-폴더)의 `review_cause` 코드 10개를 따른다.

### 1.1 확인한 대표 실패·비교 사례

| 사례 출처 | 이미지 ID | 수치 (`conf=0.25, IoU=0.50`) | 육안 관찰 내용 | 원인 분류 (`review_cause`) |
|---|---|---|---|---|
| `run-002` `negative_fp/01_id5114.jpg` | `5114` | GT=0, FP=17 | 배경 이미지인데 횡단보도·인도에 실제 보행자 다수가 서 있다 | `annotation_error` |
| `run-002` `negative_fp/03_id11534.jpg` | `11534` | GT=0, FP=7 | 배경 이미지인데 보도에 실제 보행자가 여러 명 보인다 | `annotation_error` |
| `run-010__run-002` `improved_01_id5736.jpg` | `5736` | GT=2, `dfine-s` FP=121, `yolo9_p2-s` FP=14 | 역곡남부역사거리 주간 군중 장면이다. 양쪽 인도에 수십 명이 있는데 GT가 2개뿐이다 | `annotation_error` |
| `run-002` `fn_heavy/01_id5748.jpg` | `5748` | GT=108, FN=85 | 원거리 횡단보도 군중이다. 640×360에서 상자가 약 5×10 px로 줄고 서로 겹친다. 야간인데 `time_of_day`가 `afternoon`이다 | `small_object`, `occlusion`, `annotation_error` |
| `run-002` `fn_heavy/14_id648.jpg` | `648` | GT=42, FN=40 | 고고도 CCTV 원거리 보행자 군중이다. 대부분 극소형 객체이며 겹침이 심하다 | `small_object`, `occlusion` |
| `run-002` `low_iou_tp/01_id3597.jpg` | `3597` | 최소 IoU=0.5001 | 야간 볼라드·지주에 오검출이 생긴다. 작은 상자 1~2 px 오차로 IoU가 0.50 부근까지 떨어진다 | `background_confusion`, `localization_error`, `low_illumination` |
| `run-001__run-002` `improved_01_id4900.jpg` | `4900` | `pre9` TP=3/FN=64 → `p2` TP=35/FN=32 | 야간 역곡남부역사거리에서 미검출이 32개 줄었다. 두 모델은 구조와 학습 조건이 모두 다르다 | `small_object`, `occlusion`, `low_illumination` |
| `run-010__run-002` `degraded_01_id8245.jpg` | `8245` | `dfine-s` TP=3/FP=0/FN=0 vs `p2` TP=1/FP=3/FN=2 | AI Hub 110 우천 야간 횡단보도다. `p2`가 우산·택시 뒤 가려진 보행자의 상반신만 좁게 잡아 IoU 0.50을 못 넘겼다 | `occlusion`, `localization_error`, `low_illumination` |
| `run-002` `tp_sample/02_id14931.jpg` | `14931` | 정검출 | AI Hub 110 MP4 추출 프레임이다. 쓰러진 자세와 화면 경계 잘림을 잘 잡았다 | 정상(`tp_sample`) |

**사례를 해석하는 예**

이미지 `5114`에서 평가기는 정답 0개와 오검출 17개를 기록했다.
검토자는 횡단보도와 인도에서 실제 보행자를 확인했다.
이 장면에서는 라벨 누락을 먼저 점검한다.
17개 상자 중 몇 개가 실제 사람과 일치하는지는 별도 검수가 필요하다.

### 1.2 정성·정량 교차 관찰

1. **배경 이미지와 양성 이미지 모두에서 라벨 누락을 확인했다.**
   - `run-002`의 `val` 배경 이미지 1,387장 중 434장(31.3%)에서 FP 594개가 나왔다.
   - `id5114`와 `id11534`는 배경 이미지로 집계됐다. 두 이미지 모두 사람이 보인다.
   - `id5736`에는 사람이 여럿 보이지만 정답 상자는 2개뿐이다.
   - 라벨이 빠진 사람을 검출해도 오검출로 집계된다.
     위 594개 중 실제 오검출과 라벨 누락의 비율은 확인하지 않았다.
2. **군중 이미지에서 전체 미검출의 45.6%가 발생했다.**
   - `val` 전체 GT 59,607개 중 `small`(<32² px)이 55,516개(93.1%)다.
   - `crowd`(정답 상자 10개 이상) 1,078장(전체의 7.2%)에 GT 22,236개(37.3%)가 몰려 있다.
   - `run-002`의 `crowd` Recall은 `0.4349`, FN은 12,566개로 전체 FN(27,543개)의 45.6%를 차지한다.
   - 장소별 최하위인 `LG전자 부천랜드점 부근`(2,202장, GT 10,278개)의 `run-002` Recall은 `0.3543`(FN 6,637개), AP50-95는 `0.2293`이다.
3. **새벽 슬라이스의 정밀도는 오후보다 낮았다.**
   - `run-002`의 `dawn`(1,160장, GT 1,961개) Precision은 `0.5256`, F1은 `0.5139`로 주간(`afternoon` P `0.7538`, F1 `0.6167`)보다 크게 낮다.
   - `id3597`에서 볼라드·기둥·차량 반사를 사람으로 오검출한 사례를 관찰했다.
   - `id5748`은 육안으로 어둡게 보였다. 원본의 시간대는 `afternoon`이다. 두 정보를 구분한다.
4. **검증 F1이 가장 높은 신뢰도 기준값은 모델마다 달랐다.**
   - 공통 기준 `conf=0.25`에서 `dfine-s.7670b377.best`는 Recall `0.7148`이지만 FP가 111,115개(Precision `0.2772`, 배경 이미지 오검출 1,222/1,387장)다.
   - `best_conf=0.50`으로 올리면 Precision `0.6971`, Recall `0.5272`, F1 `0.6004`(FP 13,654개)로 바뀐다.
   - `rfdetr-s.a36bda31.best`도 `conf=0.25` F1 `0.4984`에서 `best_conf=0.40` F1 `0.5813`으로 오른다.
   - 반면 YOLO 계열 3종은 모두 `best_conf=0.25`에서 F1이 최대다.
5. **출처 간 도메인 격차와 분할 분포 불균형이 크다.**
   - `run-002` 기준 AI Hub 110(`val` 2,128장)은 AP50-95 `0.4982`, Recall `0.7870`이다.
   - AI Hub 101(`val` 12,927장)의 AP50-95는 `0.3260`, 재현율은 `0.5094`다. AP50-95 차이는 0.1722다.
   - `build.json` 기준 `val`에는 `foggy`(0장), `light=F`(0장), `resolution=HD`(0장)가 없다.
   - 반면 `train`에는 `foggy` 782장, `light=F` 4,474장, `HD` 16,151장이 있다.
   - `test`에도 `foggy` 205장, `HD` 2,523장이 있다.
   - 기존 110 이미지에서 동일 바이트 중복 35그룹을 확인했다.
     [다시 확인한 결과](../../../records/experiments/baseline-evaluation-report.md#21-데이터-품질-검증-기존-3분할)는 train–val 14쌍, train–test 13쌍, train 내부 8그룹이다.

> [!note] 갱신됨 (2026-12-20)
> 혼합 v2 val의 분할 간 동일 파일은 0그룹이다.
> 안개 205장, HD 2,523장, 군중 1,219장이 포함된다.
> 101의 `light=F`는 여전히 0장이다.
> [메타데이터 분포](../../../specs/data/metadata-schema.md#31-density-경계)를 확인한다.

---

## 2. 개선 전략 및 실험 설계

모든 전략은 **관찰 → 문제 정의 → 원인 가설 → 개선 전략 → 실험 설계 → 평가 기준** 형식을 따른다.
우선순위는 P0(최우선) → P1(높음) → P2(중간) 순이다.
아래 실험은 제안 단계다. 태그는 [변경 대상 9종](../../../../../src/tracking/schema.py)을 쓴다.
여러 대상을 함께 바꾸면 `change.scope=multi`와 `change.secondary_targets`를 기록한다.

### 전략 1 [P0 | 데이터 품질]: 누락 라벨 정제 및 110 중복 제거

- **관찰**:
  - `val` 배경 이미지 `id5114`(FP 17), `id11534`(FP 7)와 양성 군중 `id5736`(GT 2, `dfine-s` FP 121)에서 실제 보행자가 대량 누락됐다.
  - AI Hub 110에서 동일 바이트 중복 35개 그룹(분할 간 27쌍, `train` 내부 8쌍)이 나왔다.
- **문제 정의**:
  - 정답 상자가 누락되면 실제 사람이 학습에서 배경으로 처리될 수 있다.
  - 분할 간 중복 27쌍 때문에 110 성능이 높게 측정됐을 수 있다.
- **원인 가설**:
  - 101 원본의 군중·원거리 장면에서 정답 상자가 빠졌을 수 있다.
  - 110의 서로 다른 영상에 같은 정지 프레임이 포함됐을 수 있다.
    중복이 생긴 단계는 확인하지 않았다.
- **개선 전략**:
  - (1) v2는 train을 유지했다. 학습 영상과 연결된 촬영 묶음을 val에서 제외했다.
    train 내부 8그룹을 변경하려면 새 학습 실험으로 분리한다.
  - (2) `yolo9_p2-s`와 `dfine-s` 두 모델 모두 신뢰도 0.65 이상으로 사람을 검출한 배경 이미지를 고른다.
    오검출이 많은 양성 이미지도 검수 후보에 넣는다.
    사람이 검토한 뒤 평가에서 제외할 영역을 표시한다.
- **실험 설계**:
  - 대상 모델: `yolo9_p2-s`, `dfine-s`.
  - 통제 변수: `imgsz=640`, 50 epoch, 동일 하이퍼파라미터.
  - 비교군: 기존 `detect-person-all-640` vs 중복 제거·고신뢰 누락 후보 필터 적용 `v3` 학습본(평가는 동일 클린 `val` 기준).
  - 변경 대상은 `change.target=dataset`이다. `change.method`에는 `dedup_and_noisy_label_filter` 값을 쓴다.
- **평가 기준**:
  - `report.json`의 `checks.duplicate_content_groups_cross_split`이 0인지 확인한다. 분할 내부 중복은 별도로 기록한다.
  - 클린 `val` 기준 `AP50-95` +0.010 이상 또는 `neg/fp_images` 25% 이상 감소(Recall 저하 0.005 이내).

### 전략 2 [P0 | 데이터 전처리]: 고해상도 입력(960~1280) 및 타일링(SAHI)

- **관찰**:
  - `val` GT의 93.1%(55,516/59,607)가 `small`이다.
  - `run-002`의 `recall_medium`은 `0.8691`이지만 `recall_small`은 `0.5135`다.
  - `id5748`, `id648`, `id4900`에서 원거리 보행자가 640×360 축소 시 약 5×10 px로 뭉개진다.
- **문제 정의**:
  - FHD(1920×1080) CCTV 영상을 640×360으로 1/3 축소하면 원거리 보행자의 형태 정보와 경계가 사라진다.
- **원인 가설**:
  - P2 헤드(stride 4)를 써도 5×10 px 객체는 특징 맵 1~2셀에 불과하다.
  - 입력 픽셀 자체가 부족해 표현력 상한에 걸렸다.
- **개선 전략**:
  - (A) 학습·추론 해상도를 `imgsz=960` 또는 `1280`으로 높인다(원본 101 FHD 이미지에서 새 축소본 생성).
  - (B) 640 모델을 유지하되 원거리 고고도 카메라에만 2×2 겹침 타일 추론(SAHI 방식)을 비교한다.
- **실험 설계**:
  - 실험 2A: `yolo9_p2-s`를 `imgsz=960`, `1280`으로 각각 fine-tuning 후 `val` 평가.
  - 실험 2B: 기존 `yolo9_p2-s.04c4875f.best`에 학습 없이 타일 추론(2×2, overlap 0.2)을 적용해 `val` 평가.
  - RTX 5070 Ti batch=1 지연 시간(`latency.json`)과 Orin Nano 30 fps 예산(33.3 ms/frame) 대비 가능성을 함께 기록한다.
  - 입력 해상도와 타일 분할은 `change.target=preprocessing`을 쓴다.
    `change.method`는 `imgsz_960`, `imgsz_1280`, `sahi_tile_2x2` 중에서 고른다.
    타일 병합 규칙만 바꿀 때는 `change.target=postprocess`를 쓴다.
- **평가 기준**:
  - `val` `AP_small` +0.040 이상, `crowd` Recall +0.080 이상(`0.4349` → `0.515+`).
  - `LG전자 부천랜드점 부근` Recall +0.100 이상(`0.3543` → `0.455+`).
  - RTX 5070 Ti p95 지연이 목표 배포 예산 계산 범위 안에 드는지 확인한다.

### 전략 3 [P1 | 후처리·보정]: 모델별 신뢰도 보정(Temperature Scaling)과 클래스별 NMS·Soft-NMS

- **관찰**:
  - `dfine-s.7670b377.best`는 `conf=0.25`에서 F1 `0.3995`(FP 111,115), `best_conf=0.50`에서 F1 `0.6004`(FP 13,654)다.
  - `yolo9_p2-s.04c4875f.best`는 `crowd`에서 Precision `0.8223`으로 높지만 Recall이 `0.4349`로 낮고, `id8245`처럼 겹친 보행자에서 IoU 0.50 미달과 중복 상자가 발생한다.
- **문제 정의**:
  - 모델 계열마다 신뢰도 분포가 달라 단일 운영 임계값을 쓰기 어렵다.
  - 밀집 보행자 구간에서 표준 hard NMS(`iou=0.6`)가 인접 보행자 상자를 억제할 수 있다.
- **원인 가설**:
  - DETR 계열은 Hungarian 매칭과 focal loss 특성상 저신뢰 쿼리가 0.25~0.45 구간에 많이 남는다.
  - 군중 겹침 구간에서 보행자 간 실제 IoU가 0.5~0.6을 넘어 hard NMS에 의해 하나가 지워진다.
- **개선 전략**:
  - (A) `val` 예측으로 모델별 운영 임계값(`best_conf`)과 post-hoc temperature scaling을 적용해 확률을 보정한다.
  - (B) `yolo9_p2-s`의 추론 NMS `iou`를 `0.60`, `0.65`, `0.70` 및 Soft-NMS(Gaussian)로 비교한다(평가는 동일 조건 기준과 운영 조건 기준을 분리해 기록).
- **실험 설계**:
  - v2에서 새로 수집한 예측으로 신뢰도 기준을 비교한다.
  - 저장한 예측은 이미 후처리를 거쳤다. NMS 변경 시 다시 추론한다.
  - [고정 조건 비교](../../../specs/evaluation/evaluation-protocol.md#10-비교-규칙)는 추론 IoU가 다른 실행을 거부한다. 변경 실험은 별도로 보고한다.
  - 변경 대상은 `change.target=postprocess`이다. `change.method`에는 `nms_iou_sweep` / `temp_scaling` 값을 쓴다.
- **평가 기준**:
  - `crowd` Recall +0.020 이상 증가하면서 전체 `val` Precision 하락 0.015 이내, F1 순증가(+0.005 이상).
  - DETR 계열의 ECE(Expected Calibration Error) 감소 및 `best_conf` F1 유지.

### 전략 4 [P1 | 데이터셋 분포]: `val` 분할 계층화 보완 (`foggy`, `light=F`, `HD`, `crowd`)

- **관찰**:
  - `build.json` 기준 `val`에는 `foggy` 0장(`train` 782, `test` 205), `light=F` 0장(`train` 4,474), `resolution=HD` 0장(`train` 16,151, `test` 2,523)이다.
  - 반대로 `val`의 `crowd`는 1,078장(최대 112명)으로 `test` 148장(최대 23명)의 7.3배다.
  - `val`의 `road_type=mid_block`은 8,011장(62%)인 반면 `test`는 `intersection`이 9,031장(70%)이다.
- **문제 정의**:
  - 당시 3분할의 `val`만으로 모델을 고르면 `foggy`·`HD`·`light=F` 성능을 검증할 수 없고, 특정 군중 장소(역곡남부역사거리·LG전자 부천랜드점)에 과도하게 편중된다.
- **원인 가설**:
  - 장소 단위 분할(`v2`)이 장소 수와 이미지 수 균형만 맞추고 날씨·해상도·군중 비율을 제약 조건에 넣지 않았다.
- **개선 전략**:
  - 장소·촬영 묶음 누출 금지 원칙을 유지하면서, `propose_splits.py`의 다목적 최적화 제약에 `foggy`, `HD`, `crowd`, `road_type` 비율을 넣은 분할안(`v3`)을 검토한다.
  - 기존 v2 기준선은 보존한다. 배정이 달라지면 [별도 릴리스](../../../specs/data/dataset-identity.md#3-변경-판단표)로 관리한다.
- **실험 설계**:
  - 새 배정안을 검토할 때는 기존 v2를 유지한다. 후보별 `train`과 `val` 분포를 비교한다.
  - MLflow 태그는 `change.target=dataset`, `change.method=stratified_location_split_v3`.
- **평가 기준**:
  - 분할 간 장소·촬영 묶음·파일 해시 누출 0건.
  - 후보 `val`의 `foggy`, `HD`, `crowd`, `dawn`별로 최소 100장을 확보하는 방안을 검토한다.

### 전략 5 [P1 | 데이터 증강]: 저조도·소형·가림 특화 증강

- **관찰**:
  - `run-002`의 `dawn` Precision은 `0.5256`(F1 `0.5139`)으로 주간보다 0.228 낮다.
  - `id3597`(야간 볼라드 오검출), `id8245`(우천 야간 우산·차량 가림)에서 저조도 오검출과 부분 가림 위치 오차가 확인됐다.
  - `small` 객체가 93.1%이지만 기본 YOLO 증강(Mosaic·RandomAffine)은 작은 객체를 더 축소하거나 경계에서 잘라낼 수 있다.
- **문제 정의**:
  - 저조도 배경 구조물(볼라드·기둥·반사광)과 보행자 구분이 약하고, 부분 가림 시 전체 상자 추정이 부정확하다.
- **원인 가설**:
  - `train`에 `dawn`이 2,313장(3.3%)뿐이며 `light=F`도 4,474장(6.4%)으로 주간 대비 희소하다.
  - 기본 HSV 밝기 변화 범위가 야간·우천 반사광과 노이즈를 충분히 모사하지 못한다.
- **개선 전략**:
  - (A) 저조도·우천 모사 증강(gamma/brightness 하향, Gaussian noise, motion blur, glare)을 확률적으로 적용한다.
  - (B) 소형 객체 보존을 위해 Copy-Paste(작은 보행자 패치 합성)와 scale-down 하한 조정(과도한 축소 억제)을 실험한다.
  - (C) 부분 가림 대응으로 Random Erasing / Cutout을 약한 비율로 적용한다.
- **실험 설계**:
  - 대상 모델: `yolo9_p2-s` (통제군 `run-003`과 동일 시드·에폭).
  - 증강 3개 축(저조도, 소형 Copy-Paste, 가림 Cutout)을 1개씩 순차 ablation 한다.
  - 변경 대상은 `change.target=augmentation`이다. `change.method`에는 `lowlight_aug` / `small_copypaste` / `occlusion_erasing` 값을 쓴다.
- **평가 기준**:
  - `val` 전체 `AP50-95` 유지 또는 상승하면서 `dawn` Precision +0.080 이상(`0.5256` → `0.6056` 이상), `dawn` F1 +0.050 이상.
  - `val` `neg/fp_images` 증가하지 않음.

### 전략 6 [P1 | 학습 전략]: 과적합 완화(학습률 스케줄·EMA·조기 종료) 및 배경 이미지·고난도 표본 균형

- **관찰**:
  - [학습 5건](../../../records/experiments/baseline-comparison-e50.md) 모두 첫 50에폭 안에서는 30~40에폭에 최고점을 기록했다.
  - 연장 뒤 YOLOX-S, YOLO9-S와 P2의 최고점은 80~90에폭으로 바뀌었다. 전체 모델에 같은 조기 종료 시점을 적용할 근거는 부족하다.
  - `run-002`는 `val`에서 `AP50-95=0.3448`, `AR100=0.4892`이지만 `101` vs `110` 도메인 간 격차가 0.1722다.
- **문제 정의**:
  - 학습 후반에 검증 성능이 하락했다. 과적합 여부는 확인하지 않았다.
- **원인 가설**:
  - 모델별 학습률 일정과 증강 종료 시점이 후반 성능에 영향을 줬을 수 있다.
  - `101`의 `sunny` 주간 단순 프레임 비중이 높아 `dawn`·`crowd`·`rainy` 손실 기여도가 작다.
- **개선 전략**:
  - (A) Cosine LR + warmup + 후반 10 epoch close-mosaic + weight decay/EMA 점검 + patience 기반 early stopping 적용.
  - (B) `dawn`, `crowd`, `rainy` 슬라이스 이미지 가중 샘플링(oversampling 1.5~2.0×)을 비교한다.
- **실험 설계**:
  - 대상 모델: `yolo9_p2-s`, `dfine-s`.
  - 통제군: 기존 50 epoch 기본 설정(`run-003`, `run-005`).
  - (A) 학습률과 증강 종료 시점을 함께 바꾼다. `change.target=hyperparameter`, `change.secondary_targets=finetuning`, `change.method=lr_schedule_close_mosaic`를 쓴다.
  - (B) 표본 비중은 `change.target=dataset`, `change.method=hard_slice_oversampling`으로 기록한다.
- **평가 기준**:
  - 마지막 epoch과 best epoch의 `val AP50-95` 격차 50% 이상 축소.
  - `val` 전체 `AP50-95` +0.010 이상 및 `crowd`·`dawn` F1 동시 상승.

### 전략 7 [P2 | 모델 아키텍처]: P2 고해상도 헤드 확장과 속도-정확도 균형 탐색

- **관찰**:
  - 학습한 `yolo9-s`와 `yolo9_p2-s`의 검증 AP50-95는 `0.2895`와 `0.3448`이다(+0.0553).
    `AP_small`은 `0.2591`과 `0.3209`다(+0.0618).
    이 비교만으로 P2 헤드의 효과를 분리할 수 없다.
  - 반면 `medium` 이상 객체와 110 도메인에서는 `dfine-s.7670b377.best`가 더 강하다(`AP_medium` `0.6791` vs `0.6299`, 110 `AP50-95` `0.5306` vs `0.4982`).
  - 지연 시간은 RTX 5070 Ti batch=1 기준 `yolox-s` 5.19 ms < `yolo9-s` 7.69 ms < `dfine-s` 8.76 ms < `yolo9_p2-s` 9.98 ms < `rfdetr-s` 14.00 ms다.
- **문제 정의**:
  - 소형 객체 강점(`yolo9_p2-s`)과 중형·가림 강점(`dfine-s`), 속도 여유(`yolox-s`)가 모델마다 갈린다.
- **원인 가설**:
  - P2의 stride 4 특징 맵이 101의 소형 보행자 검출에 기여했을 수 있다.
  - Transformer 디코더(`dfine-s`)는 전역 문맥을 써서 `id8245` 같은 우산·차량 가림에서 전체 신체 경계를 더 잘 추정한다.
- **개선 전략**:
  - (A) Orin Nano 30 fps 제약을 먼저 실측해 허용 가능한 모델 크기 상한을 확정한다.
  - (B) 여유가 있으면 `yolo9_p2-m` 또는 P2 헤드 + 경량 주의 모듈(attention) 구성을 실험한다.
  - (C) `dfine-s`의 입력 해상도를 높이거나(전략 2와 결합) `best_conf=0.50` 운영 조건에서 `yolo9_p2-s`와 Orin Nano TensorRT 속도를 비교한다.
- **실험 설계**:
  - 대상: `yolo9_p2-s` vs `yolo9_p2-m` vs `dfine-s` (동일 데이터·해상도).
  - 모델 크기는 `change.target=architecture`, `change.method=p2_scale_m`으로 기록한다.
  - 입력 해상도는 `change.target=preprocessing`, `change.method=dfine_highres`로 기록한다.
- **평가 기준**:
  - `val AP50-95` +0.020 이상이면서 목표 배포 기기(Orin Nano) 30 fps(≤33.3 ms) 조건 충족.

### 전략 8 [P2 | 도메인 적응]: AI Hub 101 ↔ 110 출처 격차 및 미학습 카메라 일반화

- **관찰**:
  - 학습한 모든 모델에서 AI Hub 110(`val AP50-95` 0.4982~0.5306)이 AI Hub 101(`0.2981`~`0.3260`)보다 훨씬 높다.
  - AI Hub 101 내부에서도 장소 간 편차가 매우 크다(`연구단지네거리` AP `0.4712` vs `LG전자 부천랜드점 부근` AP `0.2293`).
- **문제 정의**:
  - 고고도 광각 도로 CCTV(101 `mid_block`)와 저고도 좁은 어린이보호구역 CCTV(110)의 시점·스케일 차이가 크다.
  - 101 내에서도 카메라 설치 고도와 화각에 따라 성능이 2배 이상 차이 난다.
- **원인 가설**:
  - 101과 110은 보행자 평균 크기, 배경 밀도, 촬영 각도가 크게 다르다.
  - 학습 장소 수가 제한적이라 새 카메라 화각에 일반화가 부족하다.
- **개선 전략**:
  - (A) 101과 110을 함께 학습하되 원근·스케일 다양성을 넓히는 multi-scale training(`imgsz` ±20% 변동)을 적용한다.
  - (B) 향후 실제 배포 대상 카메라 환경(고고도 광각 vs 저고도 횡단보도)에 맞춰 도메인 가중치를 조정하거나 소량 대상 도메인 파인튜닝 절차를 준비한다.
- **실험 설계**:
  - `yolo9_p2-s`에서 고정 640 학습 vs multi-scale 학습(`512~768`)을 비교하고, 101 최하위 장소(`LG전자 부천랜드점 부근`, `소사회주로삼거리`)와 110 슬라이스를 함께 본다.
  - 변경 대상은 `change.target=preprocessing`이다. `change.method`에는 `multiscale_domain_generalization` 값을 쓴다.
- **평가 기준**:
  - 101 최하위 2개 장소 평균 `AP50-95` +0.025 이상 상승하면서 110 `AP50-95` 하락 0.010 이내.

---

## 3. 권장 실험 실행 로드맵 (Phase 2 이후)

| 순서 | 전략 | 변경 대상 | 선행 조건 | 기대 효과 |
|---|---|---|---|---|
| 1 | 전략 3 (후처리·보정) | `postprocess` | v2 평가 지표 검증 | `dfine-s`와 `rfdetr-s`의 F1 변화와 군중 이미지의 NMS 영향 확인 |
| 2 | 전략 1 (중복 제거·누락 후보 점검) | `dataset` | 사람 검수 1회 | 분할 간 중복 0건과 라벨 누락 감소 여부 확인 |
| 3 | 전략 2 (고해상도 `960`/`1280` · 타일) | `preprocessing` / `postprocess` | Orin Nano 속도 예산 확인 | `AP_small`과 군중 장면 재현율의 개선 폭 측정 |
| 4 | 전략 5 + 6 (저조도·소형 증강 + LR/과적합) | `augmentation` / `hyperparameter` / `finetuning` / `dataset` | 전략 1 완료 | 새벽 장면의 정밀도와 학습 후반 성능 하락 여부 확인 |
| 5 | 전략 4 + 7 + 8 (분할 보완·모델 확장·도메인) | `dataset` / `architecture` / `preprocessing` | 1~4 결과 반영 | 전체 조건 강건성 및 배포 속도·정확도 최종 확정 |

> [!note] 결과 해석
> 현재 2분할에는 독립 test가 없다.
> 같은 val에서 조건을 고르고 측정한 수치는 검증 결과로 보고한다.

관련 페이지: [baseline-evaluation-report](../../../records/experiments/baseline-evaluation-report.md), [phase2-plan](../roadmap/phase2-plan.md), [evaluation-protocol](../../../specs/evaluation/evaluation-protocol.md)
