"""Chrome에서 MLflow 실험 태그와 실행, 입력 URI, 지표, 아티팩트를 확인한다."""

import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

ROOT = Path("outputs/inventory/mlflow-names")
URL = "http://localhost:5000"


def inspect_run(page, eid, group, rid, title, output, first):
    page.goto(f"{URL}/#/experiments/{eid}/runs/{rid}", wait_until="domcontentloaded")
    page.wait_for_function(
        "id => document.body.innerText.includes(id) && document.body.innerText.includes('dataset.path')",
        arg=rid, timeout=20000,
    )
    kind = group["kind"]
    folder = group["path"]
    body = page.locator("body").inner_text()
    assert group["name"] in body and title in body and "Finished" in body, rid
    assert "dataset.path\n: " + folder in body and "Metrics (" in body, rid
    assert not re.search("Error loading|Failed to load|permission to access", body), rid
    response = page.request.get(f"{URL}/api/2.0/mlflow/runs/get", params={"run_id": rid})
    assert response.ok, response.status
    run = response.json()["run"]
    tags = {r["key"]: r["value"] for r in run["data"]["tags"]}
    assert tags["mlflow.runName"] == title == run["info"]["run_name"]
    assert tags["kind"] == kind and tags["dataset"] == tags["dataset.name"] == Path(folder).name
    assert run["info"]["experiment_id"] == eid and run["data"]["metrics"]
    splits = {"train": {"train", "val"}, "eval": {"val"}, "compare": set()}[kind]
    sources = [r["dataset"] for r in run.get("inputs", {}).get("dataset_inputs", [])]
    uri = "file:///app/" + folder
    assert {r["name"] for r in sources} == {Path(folder).name + ":" + s for s in splits}
    assert all(json.loads(r["source"])["uri"] == uri for r in sources)
    if first:
        page.wait_for_timeout(750)
        page.screenshot(path=output / f"run-{eid}.png")
        if sources:
            page.get_by_text(Path(folder).name + ":", exact=False).first.click()
            page.get_by_text("Path: " + uri, exact=False).first.wait_for(timeout=6000)
            page.screenshot(path=output / f"dataset-{eid}.png")
            page.keyboard.press("Escape")
        page.get_by_role("tab", name="Artifacts").click(timeout=5000)
        filename = "run.json" if kind == "train" else "metrics.json"
        page.get_by_text(filename, exact=True).first.wait_for(timeout=8000)
        page.screenshot(path=output / f"artifacts-{eid}.png")
    return {"metrics": len(run["data"]["metrics"]), "inputs": len(sources), "kind": kind}


def main(stage):
    output = ROOT / stage
    output.mkdir(exist_ok=True)
    groups = json.loads((ROOT / "plan.json").read_text())["groups"]
    plan = "folder-names.json" if stage.startswith("titles-folder-") else "run-names.json"
    names = json.loads((ROOT / plan).read_text()) if stage.startswith("titles-") else {}
    runtime = Path("outputs/inventory/browser/runtime").absolute()
    libs = f"{runtime}/usr/lib/x86_64-linux-gnu:{runtime}/lib/x86_64-linux-gnu"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path="/opt/google/chrome/chrome", headless=True,
            env={**os.environ, "LD_LIBRARY_PATH": libs},
            args=["--no-sandbox", "--no-proxy-server", "--disable-dev-shm-usage", "--disable-gpu"],
        )
        page = browser.new_page(viewport={"width": 1900, "height": 1080})
        errors = []

        def check(response):
            path = urlsplit(response.url).path
            if response.status == 404 and path == "/ajax-api/2.0/mlflow/users/current":
                return  # 로컬 인증 미사용 환경의 기존 응답
            if response.status >= 400:
                errors.append([path, response.status])

        page.on("response", check)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(URL + "/#/experiments")
        page.get_by_text(groups["9"]["name"], exact=True).first.wait_for()
        text = page.locator("body").inner_text()
        for group in groups.values():
            assert re.search(re.escape(group["name"]) + r"\n[^\n]+\n[^\n]+\n-\nkind\n: "
                             + group["kind"] + r"\n", text), text[:1200]
        page.screenshot(path=output / "experiments.png")
        results = {}
        try:
            for eid, group in groups.items():
                if names:
                    table = browser.new_page(viewport={"width": 2100, "height": 1500})
                    table.on("response", check)
                    table.on("pageerror", lambda error: errors.append(str(error)))
                    table.goto(f"{URL}/#/experiments/{eid}/runs?workflowType=machine_learning")
                    for rid in group["runs"]:
                        link = table.locator(f'a[href="#/experiments/{eid}/runs/{rid}"]').first
                        assert link.inner_text(timeout=15000) == names[rid]["after"], rid
                    if plan == "folder-names.json":
                        header = table.locator(".ag-header-cell").filter(has_text="Run Name").first
                        box = header.locator(".ag-header-cell-resize").bounding_box()
                        x, y = box["x"] + 2, box["y"] + box["height"] / 2
                        table.mouse.move(x, y)
                        table.mouse.down()
                        table.mouse.move(x + 600, y, steps=20)
                        table.mouse.up()
                        assert header.bounding_box()["width"] >= 750
                    table.wait_for_timeout(500)
                    table.screenshot(path=output / f"runs-{eid}.png")
                    table.close()
                for i, (rid, stamp) in enumerate(group["runs"].items()):
                    title = names[rid]["after"] if names else stamp
                    results[rid] = inspect_run(page, eid, group, rid, title, output, i == 0)
                print(eid, group["kind"], len(group["runs"]), flush=True)
            assert len(results) == 59 and not errors, errors
        except Exception:
            print(page.url, page.locator("body").inner_text()[-650:], errors[:5])
            page.screenshot(path=output / "failure.png")
            raise
        finally:
            (output / "checks.json").write_text(json.dumps({"runs": results, "errors": errors}, indent=2))
            browser.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
