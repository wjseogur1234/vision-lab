# 기준 가중치 관리

이 지침은 하위 폴더에도 적용한다.

1. 기준 가중치(`.pt`)를 추가하거나 교체하면 같은 폴더의 `.pt.dvc`도 함께 갱신한다.
2. 프로젝트 루트에서 `lab`으로 `dvc add`를 실행한다.
   가중치 파일 크기는 포인터의 `outs.size`에서 관리한다. 문서에는 해당 포인터를 연결한다.
3. 포인터의 `desc`와 `meta`를 실제 가중치에 맞춘다. 모델 ID, 구조, 역할, 출처와 epoch를 확인한다. 확인하지 못한 epoch는 `null`로 적는다.
4. 해당 포인터에 `dvc status`를 실행해 가중치와 일치하는지 확인한다.

```bash
docker compose run --rm lab dvc add weights/baseline/v1/yolo9-s.pt
docker compose run --rm lab dvc status weights/baseline/v1/yolo9-s.pt.dvc
```
