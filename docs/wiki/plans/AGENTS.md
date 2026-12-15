# plans 규칙

`plans/` 페이지를 쓸 때 따른다.
위키 공통 규칙은 [wiki/AGENTS.md](../AGENTS.md)를 따른다.

## Phase 폴더

계획은 Phase별로 나눈 뒤 주제별로 모은다.

```
plans/
├── phase_0/
│   └── data/          # 데이터셋 분할과 전처리
├── phase_1/
│   ├── baseline/      # 기준 모델과 합격 기준
│   ├── experiments/   # 학습 실험 설계
│   └── tracking/      # 실행 이름과 학습 기록
└── phase_2/
    ├── roadmap/       # 통합 계획과 작업 순서
    ├── evaluation/    # 평가와 오류 분석
    └── inference/     # 추론과 API 설계
```

- Phase 정의는 [overview](../overview.md#2-진행-단계)의 진행 단계를 따른다.
- 폴더 이름은 `phase_N`이다. 새 Phase의 계획을 쓸 때 폴더를 만든다.
- 계획이 여러 Phase에 걸치면 주된 Phase의 폴더에 둔다.
- frontmatter의 `phase`에는 걸친 Phase를 모두 적는다.
- Phase 안에서 주된 주제에 맞는 폴더를 고른다.
- 주제 폴더는 `index.md`의 Phase 아래 소제목과 맞춘다.
- 주제 폴더 안에는 하위 폴더를 만들지 않는다.

## 상태

모든 계획 페이지의 frontmatter에 `status`를 적는다.

| 상태 | 뜻 |
|---|---|
| `대기` | 아직 시작하지 않았다 |
| `진행` | 작업 중이다. 열린 항목이 남았다 |
| `완료` | 완료 조건을 모두 만족했다 |
| `보류` | 멈췄다. 이유를 본문에 적는다 |

- 상태는 코드, 설정, 실행 결과로 확인한 뒤 바꾼다.
- `완료`로 바꾸면 근거를 본문에 링크한다. 예: 검증 기록, 실행 결과, `specs/` 페이지.
- 상태를 바꾸면 `index.md`의 상태 표시도 함께 고친다.
