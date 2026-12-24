"""검토 커밋 b2242be의 검증 증거로 배치 하나를 검토하거나 활성화한다."""

import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from data.identity import Identity
from data.registry import REGISTRY, RUN_INPUTS, Registry
from tracking.provenance import dataset_hash_source
from utils.file_io import read_csv, read_json, read_yaml, sha256_file, write_json

BASE = Path("outputs/inventory")
BACKUP = BASE / "recovery-b2242be"
HEAD = "b2242be8912fe7abd335706aeecafd83443e48e3"
T = "detect-person-110-100k"
R = T + "-640"
M = "detect-person-all"
# 접미사를 파싱하지 않는다. 동일 장소 정책의 표본 두 세대는 원본 배정표로 구분했다.
BATCHES = {
    "A": [
        "aihub101-ped-mini",
        "aihub101-ped-mini-2split",
        "person-mini",
        "person-mini-2split",
        M + "-mini",
        M + "-mini-2split",
    ],
    "B": [
        "aihub101-ped",
        "aihub101-ped-2split",
        T,
        T + "-2split",
        R,
        R + "-2split",
        R + "-2split-v2",
    ],
    "C": [
        R + "-review-v1",
        R + "-review-v1-2split",
        R + "-2split-v3",
        M,
        M + "-2split",
        M + "-640",
        M + "-640-2split",
        M + "-640-2split-v2",
    ],
    "D": ["aihub110-frames", T + "-frames", "person", "person-2split"],
}
REPLICAS = {"person": "aihub101-ped", "person-2split": "aihub101-ped-2split"}
PREVIOUS = {
    "person-mini": "aihub101-ped-mini",
    "person-mini-2split": "aihub101-ped-mini-2split",
    R + "-2split-v3": R + "-review-v1-2split",
}
PARENTS = {R: "detect-person-110-100k", M + "-640": M, R + "-review-v1": R}


def atomic_text(path, text):
    if path.is_symlink():
        raise ValueError(f"목록 파일 링크 거부: {path}")
    if path.exists() and path.read_text() == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(path)


def dump(doc):
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=120)


def csv_text(rows):
    import csv
    import io

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def evidence(name, ds):
    folder = Path(ds["path"])
    frames = ds["kind"] == "frames"
    if frames:
        fp = read_json(BASE / "frames" / (name + ".json"))
        spec = Identity(
            "full", "aihub110", "frames", 1, variant="filtered" if name == T + "-frames" else ""
        )
        require(fp["clips"] == 89 and fp["frames"] == int(ds["images"]), "영상 원본 연결 불일치")
        return (
            spec,
            fp,
            {
                "frame_manifest": fp["manifest"],
                "frame_prefix": name,
                "source_ids": ["aihub:110"],
                "clips": fp["clips"],
                "frames": fp["frames"],
                "change_reason": "원본 영상별 38장 추출"
                if not spec.variant
                else "보행자 양성 프레임 선별",
            },
        )
    meta = read_yaml(folder / "metadata.yaml")
    report = read_json(BASE / "checks" / (name + ".json"))
    lineage = read_json(BASE / "lineage" / (name + ".json"))
    require(
        not lineage["errors"] and lineage["counts"] == report["counts"], "배정 또는 계보 불일치"
    )
    require(report == read_json(BASE / "restored" / (name + ".json")), "복원 지문 불일치")
    require(
        report["classes"] == [[1, "person"]] and report["manifest_sha256"] == ds["manifest_sha256"],
        "라벨 또는 목록 불일치",
    )
    require(sum(report["counts"].values()) == int(ds["images"]), "이미지 개수 불일치")
    src = {("101",): "aihub101", ("110",): "aihub110", ("101", "110"): "multisource"}[
        tuple(lineage["sources"])
    ]
    variant = ""
    why = "기존 분할과 원본 배정 보존"
    if ds["profile"] == "smoke":
        variant = "mini"
        require(meta["fraction"] == 0.065, "표본 설정 불일치")
        why = "분할안 2세대의 6.5% 표본" if name in PREVIOUS else "6.5% 표본"
    elif lineage.get("review_delta"):
        variant = "reviewed"
        a, d, _ = lineage["review_delta"]
        why = f"학습 박스 {a}개 추가, {d}개 제거"
    elif lineage.get("excluded"):
        variant = "filtered"
        why = f"중복 촬영 묶음의 검증 이미지 {lineage['excluded']}장 제외"
    if name == R + "-2split-v3":
        why += ". 검증 제외 2,611장 유지"
    resized = meta.get("resized_from", {})
    if resized:
        require(report["max_side"] == resized["max_side"] == 640, "저장 해상도 불일치")
    if src == "aihub110":
        require(
            sum(report["counts"].values())
            + (meta.get("validation_exclusions") or {}).get("images", 0)
            == 100000,
            "추출 목표 불일치",
        )
    spec = Identity(
        ds["profile"],
        src,
        "person",
        2 if name in PREVIOUS else 1,
        "100k" if src == "aihub110" else "",
        "long640" if resized else "",
        variant,
        "s" + str(len(report["counts"])) + ("-location" if src == "aihub101" else ""),
    )
    plan = Path(lineage["plan"])
    require(sha256_file(plan) == lineage["sha256"], "분할안 불일치")
    return (
        spec,
        report,
        {
            "source_ids": ["aihub:" + s for s in lineage["sources"]],
            "classes": ["person"],
            "counts": report["counts"],
            "group_by": "source",
            "split_plan": str(plan),
            "split_plan_sha256": lineage["sha256"],
            "split_id": "assignment-" + report["fingerprints"]["splits"][:16],
            "ratios": lineage["ratios"],
            "group_counts": lineage["groups"],
            "parent_ref": meta.get("parent_dataset") or PARENTS.get(name),
            "change_reason": why,
            "processing": {
                "max_side": resized.get("max_side"),
                "jpeg_quality": resized.get("jpeg_quality"),
                "seed": meta.get("seed"),
            },
        },
    )


def candidate(name, ds, fo, batch):
    spec, fp, extras = evidence(name, ds)
    path = Path(ds["path"])
    hashes = fp["fingerprints"]
    uid = "ds-" + hashes["dataset"][:32]
    version, source = dataset_hash_source(path)
    require(source not in {"invalid-pointer", "missing-input"}, "기존 해시 입력 손상")
    tree = read_json(BASE / "trees" / (name + ".json"))
    ptr = Path(ds["pointer"]) if ds["pointer"] else None
    if ptr:
        require(
            sha256_file(ptr) == sha256_file(BACKUP / ptr) and version == ds["md5"][:12],
            "포인터 손상",
        )
        require((BACKUP / "restore" / path).is_dir(), "복원 누락")
    if ds["metadata_sha256"]:
        require(sha256_file(path / "metadata.yaml") == ds["metadata_sha256"], "metadata 손상")
        config = Path("configs/data") / (name + ".yaml")
        require(sha256_file(config) == sha256_file(BACKUP / config), "기존 학습 YAML 변경")
    if ds["fiftyone_id"]:
        require(
            fo and fo["registration_id"] == ds["fiftyone_id"] and not fo["errors"],
            "검수 정보 불일치",
        )
    row = {
        **spec.fields(),
        "uid": uid,
        "status": "verified",
        "aliases": [name],
        "path": str(path),
        "dataset_digest": hashes["dataset"],
        "fingerprints": hashes,
        "manifest_sha256": fp["manifest_sha256"],
        "metadata_sha256": ds["metadata_sha256"] or None,
        "split_digests": {s: r["dataset"] for s, r in fp["parts"].items()},
        "dataset_hash": version,
        "hash_source": source,
        "pointer_commit": ds["pointer_commit"] or None,
        "dvc_pointer": str(ptr) if ptr else None,
        "pointer_sha256": sha256_file(ptr) if ptr else None,
        "pointer_md5": ds["md5"] or None,
        "evidence_ref": str(BASE / batch / "validation.csv"),
        "snapshot_ref": str(BACKUP / "snapshot" / path),
        "links": {k: v.removeprefix("link:") for k, v in tree["links"].items()},
        "fiftyone": {"name": name, "registration_id": fo["registration_id"]} if fo else None,
        **extras,
    }
    reasons = []
    for k, label in [
        ("cross_split_images", "분할 간 동일 이미지"),
        ("cross_split_groups", "분할 간 그룹 중복"),
    ]:
        if fp.get(k):
            reasons.append(f"{label} {fp[k]}건")
    if reasons:
        row["status"] = "conflict"
        row["reason"] = ", ".join(reasons) + ". 원본 배정 유지, 누수 제거 후 별도 릴리스 필요"
    return row


def publish(batch, apply=False):
    require(batch in BATCHES, "배치 오류")
    require(
        not (BASE / "physical-started").exists(),
        "물리 이동 이후에는 초기 배치를 다시 발행할 수 없습니다.",
    )
    data = {d["name"]: d for d in read_csv(BACKUP / "datasets-initial.csv")}
    require(set(data) == {s for names in BATCHES.values() for s in names}, "후보 불일치")
    fo = {d["dataset_name"]: d for d in read_json(BACKUP / "fo/audit.json")}
    require(
        read_json(BASE / "runs-before.json") == read_json(BASE / "runs-regression.json"),
        "원본 실행 손상",
    )
    doc = read_yaml(REGISTRY)
    dest = BASE / batch
    dest.mkdir(exist_ok=True)
    candidates = []
    for name in BATCHES[batch]:
        row = candidate(name, data[name], fo.get(name), batch)
        candidates.append(row)
    atomic_text(dest / "candidates.yaml", dump(candidates))
    if not apply:
        for row in candidates:
            print(row["aliases"][0], row["status"], row["canonical_name"], row.get("reason", ""))
        return
    completed = doc.setdefault("batches", [])
    require(completed == list(BATCHES)[: len(completed)], "배치 순서가 다릅니다.")
    if batch not in completed:
        require(batch == list(BATCHES)[len(completed)], "선행 배치를 먼저 검증하세요.")
        completed.append(batch)
    releases = doc["releases"]
    holds = doc.setdefault("holds", [])
    results = []
    for row in candidates:
        name = row["aliases"][0]

        def existing(alias):
            return next((r for r in releases if alias in r["aliases"]), None)

        prior = existing(name)
        if row["status"] != "verified":
            require(not prior, "검증된 별칭과 충돌")
            hold = {
                "uid": row["uid"],
                "name": name,
                "status": "conflict",
                "reason": row["reason"],
                "dataset_digest": row["dataset_digest"],
            }
            if hold not in holds:
                holds.append(hold)
            action = "보류"
        elif name in REPLICAS:
            primary = existing(REPLICAS[name])
            require(
                primary
                and primary["fingerprints"] == row["fingerprints"]
                and primary["canonical_name"] == row["canonical_name"],
                "사본 근거 불일치",
            )
            if not prior:
                primary["aliases"].append(name)
                primary.setdefault("replicas", {})[name] = {
                    k: row[k]
                    for k in (
                        "path",
                        "dataset_digest",
                        "manifest_sha256",
                        "metadata_sha256",
                        "dvc_pointer",
                        "pointer_sha256",
                        "pointer_commit",
                        "pointer_md5",
                        "dataset_hash",
                        "hash_source",
                        "fiftyone",
                        "snapshot_ref",
                    )
                }
            action = "동일 UID 사본, 단일 표준 경로 충돌로 물리 이동 보류"
        else:
            if name in PREVIOUS:
                previous = existing(PREVIOUS[name])
                require(
                    previous and previous["dataset_digest"] != row["dataset_digest"],
                    "이전 릴리스 근거 오류",
                )
                row["previous_key"] = previous["release_key"]
            if prior:
                require(
                    {k: v for k, v in prior.items() if k not in ("aliases", "replicas")}
                    == {k: v for k, v in row.items() if k != "aliases"},
                    "기존 매핑 변경 금지",
                )
            else:
                row_spec = Identity(**row["identity"])
                row_spec.destinations(Path("."))
                releases.append(row)
            action = "등록"
        registry = Registry(releases, Path("."))
        if row["status"] == "verified":
            for ref in [row["uid"], name, row["release_key"], row["canonical_name"]]:
                s = registry.resolve(ref, profile=row["profile"])
                require(
                    s.row["uid"] == row["uid"] and s.row["dataset_digest"] == row["dataset_digest"],
                    "별칭 충돌",
                )
            require(registry.resolve(name).folder.samefile(row["path"]), "원본 참조 불일치")
        results.append(
            {
                "name": name,
                "uid": row["uid"],
                "status": row["status"],
                "release_key": row["release_key"] if row["status"] == "verified" else "",
                "digest": row["dataset_digest"],
                "decision": row.get("reason", action),
                "rollback": str(dest / "previous.yaml"),
            }
        )
    if not (dest / "previous.yaml").exists():
        atomic_text(dest / "previous.yaml", REGISTRY.read_text())
    atomic_text(dest / "validation.csv", csv_text(results))
    atomic_text(REGISTRY, dump(doc))
    require(Registry.load().rows == releases, "등록 목록 재조회 오류")
    print(batch, Counter(r["decision"] for r in results))
    if batch == "D":
        finalize(data, doc)


def finalize(data, doc):
    verified = Registry.load()
    checks = read_json(BASE / "runs-before.json")
    all_rows = read_csv(BACKUP / "run-inputs-initial.csv")
    for r in all_rows:
        proof = checks["runs"][r["run_id"]]
        require(r["mlflow_run_id"] == proof["mlflow"], "MLflow ID 불일치")
        r.update(
            profile="full",
            record_sha256=proof["record_sha256"],
            input_digest="",
            snapshot_verified="true",
            reason="",
        )
        if verified.candidates(r["original_ref"]):
            row = verified.lookup(r["original_ref"])
            part = checks["inputs"][r["original_ref"]]["parts"][r["split"]]
            require(
                part["dataset"] == row["split_digests"][r["split"]]
                and row["pointer_md5"] == r["pointer_md5"],
                "실행 원본 불일치",
            )
            r.update(
                uid=row["uid"],
                release_key=row["release_key"],
                split_digest=part["dataset"],
                input_digest=part["input"],
                status="verified",
            )
        else:
            require(r["kind"] == "train", "확인되지 않은 평가")
            r.update(
                status="conflict",
                reason="과거 입력 복원 성공, 원본 분할 간 이미지 중복으로 신규 릴리스 제외",
            )
            r["split_digest"] = read_json(BASE / "historical-train.json")["parts"][r["split"]][
                "dataset"
            ]
    atomic_text(BASE / "run-inputs.csv", csv_text(all_rows))
    atomic_text(
        RUN_INPUTS,
        csv_text([{k: v for k, v in r.items() if k not in ("artifact_ref",)} for r in all_rows]),
    )
    results = {r["name"]: r for b in BATCHES for r in read_csv(BASE / b / "validation.csv")}
    for name, r in data.items():
        val = results[name]
        r.update(
            status=val["status"],
            uid=val["uid"],
            release_key=val["release_key"],
            dataset_digest=val["digest"],
            decision=val["decision"],
        )
    atomic_text(BASE / "datasets.csv", csv_text(list(data.values())))
    atomic_text(
        BASE / "conflicts.csv", csv_text([r for r in results.values() if r["decision"] != "등록"])
    )
    views = read_csv(BACKUP / "fiftyone-initial.csv")
    for view in views:
        val = results[view["dataset_name"]]
        view.update(uid=val["uid"], release_key=val["release_key"], status=val["status"])
    atomic_text(BASE / "fiftyone.csv", csv_text(views))
    write_json(
        BASE / "batches.json",
        {
            "baseline": HEAD,
            "folders": dict(Counter(r["status"] for r in data.values())),
            "inputs": dict(Counter(r["status"] for r in all_rows)),
            "registrations": dict(Counter(r["status"] for r in views)),
            "unique": len(doc["releases"]),
        },
    )


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or len(sys.argv) == 3 and sys.argv[2] != "--apply":
        raise SystemExit("batches.py A|B|C|D [--apply]")
    publish(sys.argv[1], len(sys.argv) == 3)
