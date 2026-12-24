"""운영 DB에 쓰지 않고 물리 이동 후 각 참조를 다시 검증한다."""

import json
import sqlite3
from collections import Counter
from pathlib import Path

from src.migrations.dataset_identity.batches import BACKUP, BASE, require
from src.migrations.dataset_identity.links import materialize
from src.migrations.dataset_identity.physical import dvc, tree
from src.migrations.dataset_identity.plan import PLAN, STATE

from data.execution import bind_config
from data.registry import RUN_INPUTS, Registry
from tracking.run_inputs import find
from utils.dataset_paths import recorded_path
from utils.file_io import read_csv, read_json, read_yaml, sha256_file, write_json


def main():
    reg = Registry.load(Path.cwd())
    moves = read_csv(PLAN)
    # 최초 전환 보고서를 보존한다. 통합된 별칭은 현재 복구본으로 확인한다.
    consolidated = {a for row in reg.rows for a in row.get("alias_history", {})}
    if not any(row["profile"] == "smoke" for row in reg.rows):
        moves = [m for m in moves if m["profile"] != "smoke"]
    report = read_json(STATE / ("restored-current.json" if consolidated else "restored.json"))
    require(not materialize(reg), "호환 링크 누락")
    require(
        read_json(BASE / "runs-before.json") == read_json(BASE / "runs-after.json"),
        "원래 실행 변경",
    )
    require(sha256_file(RUN_INPUTS) == sha256_file(STATE / RUN_INPUTS.name), "입력 색인 변경")
    require(
        read_json(BACKUP / "fo/current.json")["hashes"]
        == read_json(BACKUP / "fo/restore.json")["original"],
        "운영 검수 DB 변경",
    )
    for v in [2, 3]:
        name = f"detect-person-110-100k-640-2split-v{v}.json"
        require(
            read_json(BACKUP / "fo" / ("phase5-" + name))
            == read_json(BACKUP / "fo" / ("after-" + name)),
            "검수 또는 예측 누락",
        )
    before = read_json(BASE / "browser/before.json")
    after = read_json(BASE / "browser/after.json")
    require(before.keys() == after.keys() and len(before) == 17, "검수 목록 변경")
    for name, row in after.items():
        require(
            not row.get("failure")
            and not row["errors"]
            and row["media"]
            and row["samples"] == before[name]["samples"]
            and row["field"] == "ground_truth",
            "검수 화면 불일치",
        )
    for move in moves:
        path = Path(move["old_path"])
        require(path.is_dir(), "이전 폴더 누락")
        result = report["datasets"][path.name]
        if move["physical_status"] == "renamed":
            new = Path(move["new_path"])
            require(
                not new.is_symlink() and path.is_symlink() and new.samefile(path),
                "실제 이동 확인 실패",
            )
            require(
                result["tree"] == read_json(STATE / move["uid"] / "verified.json")["tree"],
                "체크아웃 해시 변경",
            )
            cfg = bind_config(
                {"dataset": move["release_key"], "dataset_scope": move["profile"]}, Path.cwd()
            )
            require(
                cfg["dataset_uid"] == move["uid"] and cfg["dataset_dir"] == str(new),
                "실행 입력 불일치",
            )
            row = reg.lookup(move["uid"])
            if row.get("original_pointer"):
                historical = reg.lookup(
                    path.name,
                    pointer_commit=row["original_pointer_commit"],
                    dvc_pointer=row["original_pointer"],
                )
                require(historical["uid"] == row["uid"], "이전 포인터 조회 실패")
        elif path.name in consolidated:
            require(
                path.is_symlink() and path.samefile(result["path"])
                and result["method"] == "호환 링크" and reg.resolve(path.name).folder.samefile(path),
                "기존 이름의 통합 경로 불일치",
            )
        else:
            require(move["physical_status"] == "held" and not path.is_symlink(), "보류 폴더 변경")
            require(result["tree"] == tree(path), "보류 데이터 변경")
        if move["validation_status"] == "verified":
            require(reg.resolve(path.name).folder.samefile(path), "이전 이름으로 조회 실패")
        else:
            require(not reg.candidates(path.name), "충돌 항목 활성화")
        if move["dvc_pointer"]:
            f = Path(move["dvc_pointer"])
            require(sha256_file(f) == sha256_file(BACKUP / f), "이전 DVC 포인터 변경")
    has_smoke = any(m["profile"] == "smoke" for m in moves)
    for old in (BACKUP / "configs/data").iterdir():
        if not has_smoke and old.suffix == ".yaml" and "smoke" in Path(read_yaml(old)["path"]).parts:
            continue
        require(
            sha256_file(old) == sha256_file(Path("configs/data") / old.name), "이전 학습 설정 변경"
        )
    refs = {}
    with sqlite3.connect("file:outputs/mlflow/mlflow.db?mode=ro", uri=True) as db:
        for name, source in db.execute("select name,dataset_source from datasets"):
            path = recorded_path(json.loads(source)["uri"], Path.cwd())
            require(
                path.is_dir()
                and (path / "annotations" / (name.split(":")[-1] + ".json")).is_file(),
                "기존 MLflow 입력 단절",
            )
            refs[name] = str(path.resolve().relative_to(Path.cwd()))
    counts = Counter()
    run_ids = set()
    for entry in read_csv(RUN_INPUTS):
        if entry["run_id"] in run_ids:
            continue
        run_ids.add(entry["run_id"])
        rows = list(find(reg, entry["run_id"]))
        require(rows == list(find(reg, entry["mlflow_run_id"])), "실행 ID 양방향 조회 실패")
        for row in rows:
            require(sha256_file(Path(row["config_ref"])) == row["config_sha256"], "원래 설정 변경")
            require(
                sha256_file(Path(row["checkpoint_ref"])) == row["checkpoint_digest"],
                "원래 체크포인트 변경",
            )
            counts[row["status"]] += 1
    require(len(run_ids) == 59 and sum(counts.values()) == 96, "실행 누락")
    for row in reg.rows:
        if not row["dvc_pointer"]:
            continue
        cfg = Path("configs/data") / (row["canonical_name"] + ".yaml.dvc")
        targets = [row["dvc_pointer"]] + ([str(cfg)] if cfg.is_file() else [])
        require(json.loads(dvc(Path.cwd(), "status", "--json", *targets)) == {}, "DVC 상태 변경")
    write_json(
        STATE / ("postflight-current.json" if consolidated else "postflight.json"),
        {
            "runs": len(run_ids),
            "input_status": counts,
            "mlflow": refs,
            "media": sum(r["media"] for r in after.values()),
            "datasets": len(after),
            "profiles": dict(Counter(r["profile"] for r in reg.rows)),
        },
    )
    print("사후 검증 통과", len(run_ids), counts)


if __name__ == "__main__":
    main()
