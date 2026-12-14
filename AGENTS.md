# AGENTS.md

## git commit 할 때

- 커밋하기 전에 항상 커밋 메시지와 대상 파일을 사용자에게 보여주고 검토를 받은 뒤 진행한다.
- 커밋 메시지는 [Conventional Commits](https://www.conventionalcommits.org/) 형식을 따른다.
  - 형식: `<type>(<scope>): <description>` (scope는 생략 가능)
  - 주요 type: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`
  - Breaking change는 type 뒤에 `!`를 붙이거나 footer에 `BREAKING CHANGE:`를 적는다.
  - 예: `docs: add glossary for residual pedestrian terms`
- 문서, 코드, 테스트는 나눠 커밋한다. 순서는 문서 → 코드 → 테스트다.
  - 문서 커밋에는 `docs/` 아래 파일과 `.md` 파일만 담는다.
  - 코드 커밋에는 문서와 테스트를 뺀 나머지를 담는다.
  - 테스트 커밋에는 `tests/`만 담는다. 예: `test(train): session 재개 흐름 검증`
  - 모든 커밋의 메시지와 대상 파일을 함께 보여주고 검토를 받는다.

## 테스트 지침

- 작업 중에는 pytest와 Ruff를 따로 실행하지 않는다.
- 사용자가 검사를 요청하면 그때 실행한다.
- 커밋 시 `.githooks/pre-commit`이 두 검사를 실행한다.
  한 번의 `lab` 실행으로 pytest와 Ruff를 모두 검사한다.
- 스테이징한 파일이 모두 `docs/` 아래 파일이나 `.md` 파일이면 훅이 검사를 건너뛴다.
- 나눠 커밋할 때는 모든 수정을 먼저 마친다.
  - 문서를 먼저 커밋한다. 훅이 검사를 건너뛴다.
  - 코드를 스테이징한다. 테스트는 작업 폴더에 둔다.
  - 코드 커밋에서 작업 폴더의 테스트까지 함께 검사한다.
  - 바로 다음 커밋에는 검사한 테스트만 모두 담는다.
  - 내용이 같으면 훅이 직전 통과 결과를 한 번 재사용한다.
  - 내용이 달라지거나 검사에 실패하면 다시 검사한다.
- 이번 변경의 실패는 고치고 다시 커밋한다.
- 기존 실패는 보고하고 수정 여부를 묻는다.
- 승인 없이 `--no-verify`를 쓰지 않는다.
- `git commit`은 Docker 연결을 위해 샌드박스 밖에서 실행한다.

## Docker 서비스

프로젝트 루트에서 `docker compose run --rm lab`을 실행한다.
전처리, 학습, 추론, 평가는 모두 `lab`에서 실행한다.

- `data/raw/`를 읽고 `data/processed/`에 결과를 쓴다.
- 중간 파일은 `data/interim/`에 쓴다. 이 폴더는 지워도 된다.
- 에이전트의 임시 스크립트와 백업은 `.agents/tmp/`에 쓴다.
  - `lab`에서는 `/app/.agents/tmp/`로 보인다.
  - 이 폴더는 git과 이미지 빌드에서 빠진다. 지워도 된다.
- 학습 결과는 `outputs/`에 쓴다. [MLflow 기록 규격](docs/wiki/specs/mlflow-tracking-spec.md)을 따른다.
- `.env`의 `RAW_DATA_DIR`은 읽기 전용으로 연결된다.
- 호스트의 NVIDIA GPU를 `lab`에 할당한다.

### 의존성 변경과 실행

호스트에서 `uv`를 실행하지 않는다. 호스트에 `.venv`를 만들지 않는다.
호스트의 `python`은 파일을 읽기만 할 때 쓴다. 예: JSON 파싱, 개수 세기.
파일 쓰기, 의존성 변경, 스크립트 실행은 모두 `lab`에서 한다.

```bash
docker compose run --rm lab uv add --group prep <패키지>
docker compose run --rm lab python scripts/data/build_coco.py --cfg job
```

- 의존성을 바꾸면 이미지를 다시 빌드한다(`docker compose build lab`).
- `uv add`가 `/opt/venv` 권한 문제로 실패하면 `pyproject.toml`을 고친다.
  그다음 `lab`에서 `uv lock`을 실행하고 이미지를 다시 빌드한다.

프로젝트 폴더 밖의 파일은 컨테이너 삭제 시 사라질 수 있다.
