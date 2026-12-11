---
type: analysis
version: "0.0.0-draft.1"
tags: [phase-2, error-analysis, qualitative, improvement-strategy, person-detection]
sources: ["wiki/phase_2/analyses/phase2-plan.md", "wiki/phase_2/analyses/baseline-evaluation-report.md", "wiki/phase_2/concepts/evaluation-protocol.md", "wiki/phase_2/concepts/metadata-schema.md", "wiki/phase_1/analyses/baseline-comparison-e50.md"]
created: 2026-12-11
updated: 2026-12-11
---

# Phase 2 오류 분석 및 성능 개선 전략

이 문서는 `detect-person-all-640`의 `val` 정량·slice·정성 분석 결과를 정리한다.
관찰된 오류에서 다음 단계(Phase 3 이전 개선 실험)의 가설과 실험 설계를 도출한다.
모든 오류 분석과 전략 수립은 `val` 분할과 데이터 검증·메타데이터 결과만 쓴다(결정 5A).
이 단계에서 새 학습이나 재라벨링은 하지 않는다.

- 평가 결과 종합: [baseline-evaluation-report](baseline-evaluation-report.md)
- 평가 기준: [evaluation-protocol](../concepts/evaluation-protocol.md)
- 메타데이터 기준: [metadata-schema](../concepts/metadata-schema.md)

## 1. 정성 분석 요약 (val 육안 검증 사례)

기준 후보인 `yolo9_p2-s.run-003.best`(`run-002`)와 2위 모델 `dfine-s.run-005.best`(`run-010`), 사전 학습 `yolo9-s.pretrained`(`run-001`)의 `val` 시각화 이미지를 직접 확인했다.
원인 분류는 [eval-inference-architecture 5.3절](eval-inference-architecture.md#53-평가-실행-폴더-outputsevalrun-번호)의 `review_cause` 코드 10개를 따른다.

### 1.1 확인한 대표 실패·비교 사례

| 사례 출처 | 이미지 ID | 수치 (`conf=0.25, IoU=0.50`) | 육안 관찰 내용 | 원인 분류 (`review_cause`) |
|---|---|---|---|---|
| `run-002` `negative_fp/01_id5114.jpg` | `5114` | GT=0, FP=17 | 음성 이미지인데 횡단보도·인도에 실제 보행자 다수가 서 있다 | `annotation_error` |
| `run-002` `negative_fp/03_id11534.jpg` | `11534` | GT=0, FP=7 | 음성 이미지인데 보도에 실제 보행자가 여러 명 보인다 | `annotation_error` |
| `run-010__run-002` `improved_01_id5736.jpg` | `5736` | GT=2, `dfine-s` FP=121, `yolo9_p2-s` FP=14 | 역곡남부역사거리 주간 군중 장면이다. 양쪽 인도에 수십 명이 있는데 GT가 2개뿐이다 | `annotation_error` |
| `run-002` `fn_heavy/01_id5748.jpg` | `5748` | GT=108, FN=85 | 원거리 횡단보도 군중이다. 640×360에서 상자가 약 5×10 px로 줄고 서로 겹친다. 야간인데 `time_of_day`가 `afternoon`이다 | `small_object`, `occlusion`, `annotation_error` |
| `run-002` `fn_heavy/14_id648.jpg` | `648` | GT=42, FN=40 | 고고도 CCTV 원거리 보행자 군중이다. 대부분 극소형 객체이며 겹침이 심하다 | `small_object`, `occlusion` |
| `run-002` `low_iou_tp/01_id3597.jpg` | `3597` | 최소 IoU=0.5001 | 야간 볼라드·지주에 오탐이 생긴다. 작은 상자 1~2 px 오차로 IoU가 0.50 부근까지 떨어진다 | `background_confusion`, `localization_error`, `low_illumination` |
| `run-001__run-002` `improved_01_id4900.jpg` | `4900` | `pre9` TP=3/FN=64 → `p2` TP=35/FN=32 | 야간 역곡남부역사거리다. fine-tuning과 P2 헤드가 32명을 되찾았으나 원거리 군중 32명은 여전히 놓친다 | `small_object`, `occlusion`, `low_illumination` |
| `run-010__run-002` `degraded_01_id8245.jpg` | `8245` | `dfine-s` TP=3/FP=0/FN=0 vs `p2` TP=1/FP=3/FN=2 | AI Hub 110 우천 야간 횡단보도다. `p2`가 우산·택시 뒤 가려진 보행자의 상반신만 좁게 잡아 IoU 0.50을 못 넘겼다 | `occlusion`, `localization_error`, `low_illumination` |
| `run-002` `tp_sample/02_id14931.jpg` | `14931` | 정상 탐지 | AI Hub 110 MP4 추출 프레임이다. 쓰러진 자세와 화면 경계 잘림을 잘 잡았다 | 정상(`tp_sample`) |

### 1.2 정성·정량 교차 관찰

1. **누락 라벨(`annotation_error`)이 음성·양성 모두에 존재한다.**
   - `run-002`의 `val` 음성 이미지 1,387장 중 434장(31.3%)에서 FP 594개가 나왔다.
   - `id5114`, `id11534` 같은 음성 이미지뿐 아니라 `id5736`처럼 군중 양성에 GT가 2개만 달린 부분 누락 프레임도 확인했다.
   - 이는 Precision과 AP를 실제보다 낮게 만들고 학습 시 잘못된 배경 손실을 준다.
2. **원거리 극소형·군중 겹침이 전체 FN의 절반 가까이를 만든다.**
   - `val` 전체 GT 59,607개 중 `small`(<32² px)이 55,516개(93.1%)다.
   - `crowd`(10명 이상) 1,078장(전체의 7.2%)에 GT 22,236개(37.3%)가 몰려 있다.
   - `run-002`의 `crowd` Recall은 `0.4349`, FN은 12,566개로 전체 FN(27,543개)의 45.6%를 차지한다.
   - 장소별 최하위인 `LG전자 부천랜드점 부근`(2,202장, GT 10,278개)의 `run-002` Recall은 `0.3543`(FN 6,637개), AP50-95는 `0.2293`이다.
3. **새벽·야간 저조도 구간에서 배경 오탐이 급증한다.**
   - `run-002`의 `dawn`(1,160장, GT 1,961개) Precision은 `0.5256`, F1은 `0.5139`로 주간(`afternoon` P `0.7538`, F1 `0.6167`)보다 크게 낮다.
   - `id3597`에서 보듯 야간 볼라드·기둥·차량 반사가 사람으로 오탐된다.
   - `id5748`처럼 실제 야간 장면이 `afternoon`으로 기록된 메타데이터 잡음도 있다.
4. **DETR 계열과 YOLO 계열의 신뢰도 보정(calibration) 특성이 크게 다르다.**
   - 공통 기준 `conf=0.25`에서 `dfine-s.run-005.best`는 Recall `0.7148`이지만 FP가 111,115개(Precision `0.2772`, 음성 오탐 1,222/1,387장)다.
   - `best_conf=0.50`으로 올리면 Precision `0.6971`, Recall `0.5272`, F1 `0.6004`(FP 13,654개)로 정상화된다.
   - `rfdetr-s.run-007.best`도 `conf=0.25` F1 `0.4984`에서 `best_conf=0.40` F1 `0.5813`으로 오른다.
   - 반면 YOLO 계열 3종은 모두 `best_conf=0.25`에서 F1이 최대다.
5. **출처 간 도메인 격차와 분할 분포 불균형이 크다.**
   - `run-002` 기준 AI Hub 110(`val` 2,128장)은 AP50-95 `0.4982`, Recall `0.7870`이다.
   - AI Hub 101(`val` 12,927장)은 AP50-95 `0.3260`, Recall `0.5094`로 0.1722 낮다.
   - `build.json` 기준 `val`에는 `foggy`(0장), `light=F`(0장), `resolution=HD`(0장)가 없다.
   - 반면 `train`에는 `foggy` 782장, `light=F` 4,474장, `HD` 16,151장이 있다.
   - `test`에도 `foggy` 205장, `HD` 2,523장이 있다.
   - 또한 TASK-01 검증에서 AI Hub 110의 동일 바이트 중복 35개 그룹(분할 간 27쌍: `train,val` 13쌍, `test,train` 14쌍; `train` 내부 8쌍)을 발견했다.

---

## 2. 개선 전략 및 실험 설계

모든 전략은 **관찰 → 문제 정의 → 원인 가설 → 개선 전략 → 실험 설계 → 평가 기준** 형식을 따른다.
우선순위는 P0(최우선) → P1(높음) → P2(중간) 순이다.

### 전략 1 [P0 | 데이터 품질]: 누락 라벨 정제 및 110 중복 제거

- **관찰**:
  - `val` 음성 이미지 `id5114`(FP 17), `id11534`(FP 7)와 양성 군중 `id5736`(GT 2, `dfine-s` FP 121)에서 실제 보행자가 대량 누락됐다.
  - AI Hub 110에서 동일 바이트 중복 35개 그룹(분할 간 27쌍, `train` 내부 8쌍)이 나왔다.
- **문제 정의**:
  - 누락 라벨이 학습 시 실제 보행자를 배경으로 벌점 주고, 검증 시 정상 탐지를 FP로 집계한다.
  - 분할 간 중복 27쌍은 AI Hub 110 일반화 성능을 낙관적으로 왜곡한다.
- **원인 가설**:
  - AI Hub 101 원본 검수에서 원거리·군중 프레임의 부분 누락과 빈 프레임 오분류가 남았다.
  - AI Hub 110 원본에서 정지 프레임이 서로 다른 클립명·시각으로 중복 저장됐다.
- **개선 전략**:
  - (1) `data/processed/` 새 버전(`v3`) 생성 시 파일 SHA-256 기준 중복 35그룹을 정리한다(분할 간 중복은 `train`에서 제거하거나 동일 분할로 묶음).
  - (2) `yolo9_p2-s`와 `dfine-s` 두 모델이 모두 `conf >= 0.65`로 합의 탐지한 `negative` 이미지와 초고FP 양성 이미지를 후보 목록으로 뽑아 사람 검수·제외(ignore) 마스크를 적용한다.
- **실험 설계**:
  - 대상 모델: `yolo9_p2-s`, `dfine-s`.
  - 통제 변수: `imgsz=640`, 50 epoch, 동일 하이퍼파라미터.
  - 비교군: 기존 `detect-person-all-640` vs 중복 제거·고신뢰 누락 후보 필터 적용 `v3` 학습본(평가는 동일 클린 `val` 기준).
  - MLflow tag: `change.target=data`, `change.method=dedup_and_noisy_label_filter`.
- **평가 기준**:
  - 중복 검사 `cross_split_duplicate_content = 0`, `duplicate_content = 0`.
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
  - 실험 2B: 기존 `yolo9_p2-s.run-003.best`에 학습 없이 타일 추론(2×2, overlap 0.2)을 적용해 `val` 평가.
  - RTX 5070 Ti batch=1 지연 시간(`latency.json`)과 Orin Nano 30 fps 예산(33.3 ms/frame) 대비 가능성을 함께 기록한다.
  - MLflow tag: `change.target=data` 또는 `postprocess`, `change.method=imgsz_960` / `imgsz_1280` / `sahi_tile_2x2`.
- **평가 기준**:
  - `val` `AP_small` +0.040 이상, `crowd` Recall +0.080 이상(`0.4349` → `0.515+`).
  - `LG전자 부천랜드점 부근` Recall +0.100 이상(`0.3543` → `0.455+`).
  - RTX 5070 Ti p95 지연이 목표 배포 예산 계산 범위 안에 드는지 확인한다.

### 전략 3 [P1 | 후처리·보정]: 모델별 신뢰도 보정(Temperature Scaling)과 클래스별 NMS·Soft-NMS

- **관찰**:
  - `dfine-s.run-005.best`는 `conf=0.25`에서 F1 `0.3995`(FP 111,115), `best_conf=0.50`에서 F1 `0.6004`(FP 13,654)다.
  - `yolo9_p2-s.run-003.best`는 `crowd`에서 Precision `0.8223`으로 높지만 Recall이 `0.4349`로 낮고, `id8245`처럼 겹친 보행자에서 IoU 0.50 미달과 중복 상자가 발생한다.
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
  - 추가 학습 없이 `run-002`, `run-010`, `run-009`의 `val` raw 추론 결과로 후처리 파라미터 스윕 수행.
  - MLflow tag: `change.target=postprocess`, `change.method=nms_iou_sweep` / `temp_scaling`.
- **평가 기준**:
  - `crowd` Recall +0.020 이상 증가하면서 전체 `val` Precision 하락 0.015 이내, F1 순증가(+0.005 이상).
  - DETR 계열의 ECE(Expected Calibration Error) 감소 및 `best_conf` F1 유지.

### 전략 4 [P1 | 데이터셋 분포]: `val` 분할 계층화 보완 (`foggy`, `light=F`, `HD`, `crowd`)

- **관찰**:
  - `build.json` 기준 `val`에는 `foggy` 0장(`train` 782, `test` 205), `light=F` 0장(`train` 4,474), `resolution=HD` 0장(`train` 16,151, `test` 2,523)이다.
  - 반대로 `val`의 `crowd`는 1,078장(최대 112명)으로 `test` 148장(최대 23명)의 7.3배다.
  - `val`의 `road_type=mid_block`은 8,011장(62%)인 반면 `test`는 `intersection`이 9,031장(70%)이다.
- **문제 정의**:
  - 현재 `val`만으로 모델을 고르면 `foggy`·`HD`·`light=F` 성능을 검증할 수 없고, 특정 군중 장소(역곡남부역사거리·LG전자 부천랜드점)에 과도하게 편중된다.
- **원인 가설**:
  - 장소 단위 분할(`v2`)이 장소 수와 이미지 수 균형만 맞추고 날씨·해상도·군중 비율을 제약 조건에 넣지 않았다.
- **개선 전략**:
  - 장소·촬영 묶음 누출 금지 원칙을 유지하면서, `propose_splits.py`의 다목적 최적화 제약에 `foggy`, `HD`, `crowd`, `road_type` 비율을 넣은 분할안(`v3`)을 검토한다.
  - 단, 기존 Phase 1·2 비교 연속성을 위해 `v2` 기준선은 보존하고 `v3`는 새 데이터셋 버전으로 분리한다.
- **실험 설계**:
  - `scripts/data/propose_splits.py`로 후보 분할안을 생성하고 `build_metadata.py` 분포 표로 `train`/`val`/`test` 간 JS-divergence를 비교한다.
  - MLflow tag: `change.target=data`, `change.method=stratified_location_split_v3`.
- **평가 기준**:
  - 분할 간 장소·촬영 묶음·파일 해시 누출 0건.
  - `val`과 `test` 모두 `foggy`, `HD`, `crowd`, `dawn` 최소 표본(각 100장 이상) 확보.

### 전략 5 [P1 | 데이터 증강]: 저조도·소형·가림 특화 증강

- **관찰**:
  - `run-002`의 `dawn` Precision은 `0.5256`(F1 `0.5139`)으로 주간보다 0.228 낮다.
  - `id3597`(야간 볼라드 오탐), `id8245`(우천 야간 우산·차량 가림)에서 저조도 오탐과 부분 가림 위치 오차가 확인됐다.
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
  - MLflow tag: `change.target=training`, `change.method=lowlight_aug` / `small_copypaste` / `occlusion_erasing`.
- **평가 기준**:
  - `val` 전체 `AP50-95` 유지 또는 상승하면서 `dawn` Precision +0.080 이상(`0.5256` → `0.605+`), `dawn` F1 +0.050 이상.
  - `val` `neg/fp_images` 증가하지 않음.

### 전략 6 [P1 | 학습 전략]: 과적합 완화(학습률 스케줄·EMA·조기 종료) 및 음성·하드샘플 균형

- **관찰**:
  - Phase 1 [baseline-comparison-e50](../../phase_1/analyses/baseline-comparison-e50.md)에서 fine-tuned 5개 모델 모두 30~40 epoch 부근에서 `val AP50-95`가 정점에 오른 뒤 50 epoch에 하락했다.
  - `run-002`는 `val`에서 `AP50-95=0.3448`, `AR100=0.4892`이지만 `101` vs `110` 도메인 간 격차가 0.1722다.
- **문제 정의**:
  - 후반 epoch 과적합으로 일반화가 떨어지고, 단순 균등 샘플링이 101 원거리 군중·새벽 같은 어려운 장면을 충분히 학습시키지 못한다.
- **원인 가설**:
  - 단일 고정 cosine 스케줄과 50 epoch 말기 낮은 정규화(weight decay, mosaic 종료 시점)가 학습 장소 배경을 암기시킨다.
  - `101`의 `sunny` 주간 단순 프레임 비중이 높아 `dawn`·`crowd`·`rainy` 손실 기여도가 작다.
- **개선 전략**:
  - (A) Cosine LR + warmup + 후반 10 epoch close-mosaic + weight decay/EMA 점검 + patience 기반 early stopping 적용.
  - (B) `dawn`, `crowd`, `rainy` 슬라이스 이미지 가중 샘플링(oversampling 1.5~2.0×)을 비교한다.
- **실험 설계**:
  - 대상 모델: `yolo9_p2-s`, `dfine-s`.
  - 통제군: 기존 50 epoch 기본 설정(`run-003`, `run-005`).
  - MLflow tag: `change.target=training`, `change.method=lr_schedule_close_mosaic` / `hard_slice_oversampling`.
- **평가 기준**:
  - 마지막 epoch과 best epoch의 `val AP50-95` 격차 50% 이상 축소.
  - `val` 전체 `AP50-95` +0.010 이상 및 `crowd`·`dawn` F1 동시 상승.

### 전략 7 [P2 | 모델 아키텍처]: P2 고해상도 헤드 확장과 속도-정확도 균형 탐색

- **관찰**:
  - 같은 `yolo9-s` 계열에서 P2 헤드 추가만으로 `val AP50-95`가 `0.2895`(`yolo9-s`) → `0.3448`(`yolo9_p2-s`)로 **+0.0553** 올랐다(`AP_small` `0.2591` → `0.3209`, **+0.0618**).
  - 반면 `medium` 이상 객체와 110 도메인에서는 `dfine-s.run-005.best`가 더 강하다(`AP_medium` `0.6791` vs `0.6299`, 110 `AP50-95` `0.5306` vs `0.4982`).
  - 지연 시간은 RTX 5070 Ti batch=1 기준 `yolox-s` 5.19 ms < `yolo9-s` 7.69 ms < `dfine-s` 8.76 ms < `yolo9_p2-s` 9.98 ms < `rfdetr-s` 14.00 ms다.
- **문제 정의**:
  - 소형 객체 강점(`yolo9_p2-s`)과 중형·가림 강점(`dfine-s`), 속도 여유(`yolox-s`)가 모델마다 갈린다.
- **원인 가설**:
  - P2 stride-4 특징 맵은 101 원거리 극소형 보행자에 결정적이다.
  - Transformer 디코더(`dfine-s`)는 전역 문맥을 써서 `id8245` 같은 우산·차량 가림에서 전체 신체 경계를 더 잘 추정한다.
- **개선 전략**:
  - (A) Orin Nano 30 fps 제약을 먼저 실측해 허용 가능한 모델 크기 상한을 확정한다.
  - (B) 여유가 있으면 `yolo9_p2-m` 또는 P2 헤드 + 경량 주의 모듈(attention) 구성을 실험한다.
  - (C) `dfine-s`의 입력 해상도를 높이거나(전략 2와 결합) `best_conf=0.50` 운영 조건에서 `yolo9_p2-s`와 Orin Nano TensorRT 속도를 비교한다.
- **실험 설계**:
  - 대상: `yolo9_p2-s` vs `yolo9_p2-m` vs `dfine-s` (동일 데이터·해상도).
  - MLflow tag: `change.target=model`, `change.method=p2_scale_m` / `dfine_highres`.
- **평가 기준**:
  - `val AP50-95` +0.020 이상이면서 목표 배포 기기(Orin Nano) 30 fps(≤33.3 ms) 조건 충족.

### 전략 8 [P2 | 도메인 적응]: AI Hub 101 ↔ 110 출처 격차 및 미학습 카메라 일반화

- **관찰**:
  - 모든 fine-tuned 모델에서 AI Hub 110(`val AP50-95` 0.4982~0.5306)이 AI Hub 101(`0.2981`~`0.3260`)보다 훨씬 높다.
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
  - MLflow tag: `change.target=training`, `change.method=multiscale_domain_generalization`.
- **평가 기준**:
  - 101 최하위 2개 장소 평균 `AP50-95` +0.025 이상 상승하면서 110 `AP50-95` 하락 0.010 이내.

---

## 3. 권장 실험 실행 로드맵 (Phase 2 이후)

| 순서 | 전략 | 변경 대상 | 선행 조건 | 기대 효과 |
|---|---|---|---|---|
| 1 | 전략 3 (후처리·보정) | `postprocess` | 없음 (학습 불필요) | 즉시 `dfine-s`/`rfdetr-s` 운영 F1 개선 및 `crowd` NMS 확인 |
| 2 | 전략 1 (중복 제거·누락 후보 점검) | `data` | 사람 검수 1회 | 데이터 누출 0건, 학습·평가 잡음 제거 |
| 3 | 전략 2 (고해상도 `960`/`1280` · 타일) | `data` / `postprocess` | Orin Nano 속도 예산 확인 | `AP_small`·`crowd` Recall 최대 폭 개선 |
| 4 | 전략 5 + 6 (저조도·소형 증강 + LR/과적합) | `training` | 전략 1 완료 | `dawn` Precision 회복, epoch 후반 하락 제거 |
| 5 | 전략 4 + 7 + 8 (분할 보완·모델 확장·도메인) | `data` / `model` | 1~4 결과 반영 | 전체 조건 강건성 및 배포 속도·정확도 최종 확정 |

> [!note] 테스트 분할 보호
> 위 1~5단계 실험과 하이퍼파라미터 선택은 모두 `val`에서만 수행한다.
> `test` 평가는 최종 후보 1~2개를 고른 뒤 1회만 실행한다(결정 5A).

관련 페이지: [baseline-evaluation-report](baseline-evaluation-report.md), [phase2-plan](phase2-plan.md), [evaluation-protocol](../concepts/evaluation-protocol.md)
