"""원본과 백업에서 각각 분리된 학습·평가 시험용 복제본을 만든다."""

import hashlib
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

import yaml


def main(after=False):
    base = Path("outputs/inventory")
    bak = base / "recovery-b2242be"
    stage = base / ("isolated-after" if after else "isolated")
    os.umask(0o077)
    stage.mkdir(exist_ok=False)
    (stage / "interim").mkdir()
    for src, rel in [
        (bak / "outputs", "outputs"),
        (Path("configs") if after else bak / "configs", "configs"),
        (Path("weights"), "weights"),
        (Path("data/registry") if after else base / "pilot/data/registry", "registry"),
        (Path("data/processed/smoke") if after else bak / "snapshot/data/processed/smoke", "smoke"),
        (bak / "artifacts", "outputs/mlflow/artifacts"),
    ]:
        print(rel, flush=True)
        shutil.copytree(src, stage / rel, symlinks=True)
    shutil.copy2(bak / "mlflow.db", stage / "outputs/mlflow/mlflow.db")
    with sqlite3.connect(f"file:{stage}/outputs/mlflow/mlflow.db?mode=ro", uri=True) as db:
        assert db.execute("pragma integrity_check").fetchone()[0] == "ok"
        assert db.execute("select count(*) from runs").fetchone()[0] == 59
    hashes = json.loads((bak / "runs-sha256.json").read_bytes())
    for relative, value in hashes.items():
        file = stage / "outputs/runs" / relative
        assert not file.samefile(Path("outputs/runs") / relative)
        with file.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == value
    for config in (stage / "outputs/runs/detect").glob("*/.hydra/config.yaml"):
        doc = yaml.safe_load(config.read_text())
        if doc.get("tracking", {}).get("kind") == "mlflow":
            doc["tracking"]["uri"] = "http://127.0.0.1:5500"
            config.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    (stage / "outputs/ISOLATED").write_text("b2242be")
    print("격리 준비 완료", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--after"]):
        raise SystemExit("isolate.py [--after]")
    main(bool(sys.argv[1:]))
