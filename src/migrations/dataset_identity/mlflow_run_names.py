"""검증된 MLflow 저장소에서 Run 표시 이름만 API로 변경한다."""

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from mlflow import MlflowClient
from src.migrations.dataset_identity.mlflow_names import (
    AFTER,
    LIVE,
    PLAN,
    ROOT,
    artifacts,
    require,
    snapshot,
)

from tracking.layout import mlflow_run_name
from utils.file_io import read_json

COPY = ROOT / "mlflow.db"
RECORD = ROOT / "run-names.json"
FULL = ROOT / "folder-names.json"


def names(full=False):
    mapping = {}
    previous = read_json(RECORD) if full else {}
    with closing(sqlite3.connect(f"file:{AFTER}?mode=ro", uri=True)) as db:
        for rid, stamp in db.execute("select run_uuid,name from runs order by run_uuid"):
            tags = dict(db.execute("select key,value from tags where run_uuid=?", (rid,)))
            require(tags["mlflow.runName"] == stamp, rid)
            kind = tags["kind"]
            if kind == "train":
                model = tags["model"] + "." + tags["local.run_id"][:8]
                require(tags["model.id"] == model + ".best", rid)
                title = mlflow_run_name(stamp, model)
            elif kind == "eval":
                title = mlflow_run_name(stamp, tags["model.id"])
            else:
                require(kind == "compare", kind)
                for side in ("run_a", "run_b"):
                    source = tags[side + ".evaluation_mlflow_run_id"]
                    result = db.execute(
                        "select value from tags where run_uuid=? and key='model.id'", (source,)
                    ).fetchone()
                    require(result == (tags[side + ".model_id"],), rid)
                title = mlflow_run_name(stamp, tags["run_a.model_id"], tags["run_b.model_id"])
            short = stamp[:10] + title[len(stamp):]
            if full:
                folder = Path("outputs/runs/detect") / stamp
                record = read_json(folder / "run.json")
                require(Path(tags["local.run_dir"]).resolve() == folder.resolve(), rid)
                require(record["mlflow"]["run_id"] == rid and record["run_name"] == stamp, rid)
                require(previous[rid] == {"before": stamp, "after": short}, rid)
                mapping[rid] = {"before": short, "after": title}
            else:
                mapping[rid] = {"before": stamp, "after": short}
    return mapping


def verify(path, mapping, state):
    expected = read_json(PLAN)["after"]
    actual = snapshot(path)
    for table in ("runs", "tags"):
        require(actual.pop(table)[0] == expected.pop(table)[0], table)
    require(actual == expected, "실행 이름 이외의 테이블이 변경됐습니다.")
    require(artifacts(path.parent / "artifacts") == read_json(PLAN)["artifacts"], "아티팩트 변경")
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        db.execute("attach database ? as old", (f"file:{AFTER}?mode=ro",))
        for table in ("runs", "tags"):
            columns = ",".join(r[1] for r in db.execute(f"pragma table_info({table})")
                               if r[1] != "name")
            where = " where key!='mlflow.runName'" if table == "tags" else ""
            for a, b in (("old", "main"), ("main", "old")):
                diff = db.execute(
                    f"select {columns} from {a}.{table}{where} except "
                    f"select {columns} from {b}.{table}{where} limit 1"
                ).fetchone()
                require(diff is None, table)
        data = db.execute(
            "select run_uuid,name,value from runs join tags using(run_uuid) where key='mlflow.runName'"
        ).fetchall()
        require(len(data) == len(mapping) == 59, "실행 누락")
        for rid, title, tag in data:
            require(title == tag == mapping[rid][state], rid)
    print(path, state, len(mapping), flush=True)


def rename(path, uri, mapping, rollback=False):
    source, target = ("after", "before") if rollback else ("before", "after")
    verify(path, mapping, source)
    client = MlflowClient(tracking_uri=uri)
    pending = []
    try:
        for rid, row in mapping.items():
            require(client.get_run(rid).info.run_name == row[source], rid)
            pending.append(rid)
            client.update_run(rid, name=row[target])
        verify(path, mapping, target)
    except Exception:
        for rid in reversed(pending):
            if client.get_run(rid).info.run_name == mapping[rid][target]:
                client.update_run(rid, name=mapping[rid][source])
        raise


def main(action):
    full = action.startswith("folder-")
    action = action.removeprefix("folder-")
    plan = FULL if full else RECORD
    if action == "rehearse":
        mapping = names(full)
        for rollback in (False, True, False):
            rename(COPY, "sqlite:///" + str(COPY.resolve()), mapping, rollback)
        plan.write_text(json.dumps(mapping, indent=2))
    elif action in ("apply", "rollback"):
        mapping = read_json(plan)
        require(mapping == names(full), "변경 계획 불일치")
        rename(LIVE, "http://mlflow:5000", mapping, action == "rollback")
    elif action == "verify":
        verify(LIVE, read_json(plan), "after")
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main(*sys.argv[1:])
