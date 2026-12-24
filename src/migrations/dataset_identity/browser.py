"""임시 검수 서비스에서 브라우저로 등록본별 샘플과 이미지 그리드를 대조한다."""

import csv
import io
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageStat
from playwright.sync_api import Error as BrowserError
from playwright.sync_api import sync_playwright

root = Path("outputs/inventory")
target = root / "browser"
runtime = (target / "runtime").absolute()
url = os.environ.get("REVIEW_URL", "http://vision-lab-review-proof:5151")


def main():
    with sync_playwright() as play:
        browser = play.chromium.launch(
            executable_path="/opt/google/chrome/chrome",
            headless=True,
            env={
                **os.environ,
                "LD_LIBRARY_PATH": f"{runtime}/usr/lib/x86_64-linux-gnu:{runtime}/lib/x86_64-linux-gnu",
            },
            args=[
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--no-sandbox",
                "--disable-background-networking",
                "--no-proxy-server",
            ],
        )
        stage = sys.argv[1]
        results = {}
        with (root / "fiftyone.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if stage.startswith("names-"):
            report = json.loads((root / "fo-names/report.json").read_text())
            rows = [dict(row, dataset_name=name) for name, row in report["datasets"].items()]
        for row in rows:
            name = row["dataset_name"]
            page = browser.new_page(viewport={"width": 1600, "height": 960})
            errors = []
            media = []

            def inspect(response, media=media, errors=errors):
                path = urlsplit(response.url).path
                if path.endswith("/media"):
                    media.append(response.status)
                if response.status >= 400:
                    errors.append([path[:40], response.status])
                if path.endswith("/graphql") and response.request.method == "POST":
                    try:
                        data = response.json()
                        if isinstance(data, dict) and data.get("errors"):
                            errors.append(["graphql", len(data["errors"])])
                    except ValueError:
                        errors.append(["graphql", 0])

            page.on("response", inspect)
            page.on("pageerror", lambda exc, errors=errors: errors.append(str(exc)[:130]))
            try:
                response = page.goto(url + "/datasets/" + name, wait_until="domcontentloaded")
                assert response.status == 200
                page.locator('[data-cy="sidebar-field-ground_truth"]').first.wait_for(timeout=25000)
                card = page.locator('[data-cy="looker"]').first
                card.wait_for(timeout=25000)
                page.wait_for_timeout(1500)
                body = page.locator("body").inner_text()
                count = f"{int(row['samples']):,}"
                assert count in body and "GraphQL API Error" not in body
                assert "ground_truth" in body
                samples = page.locator('[data-cy="looker"]').count()
                spread = []
                for canvas in page.locator('[data-cy="looker"] canvas').all()[:3]:
                    if not canvas.is_visible():
                        continue
                    image = Image.open(io.BytesIO(canvas.screenshot(timeout=5000))).convert("RGB")
                    spread.append(round(max(ImageStat.Stat(image).stddev), 2))
                assert spread and max(spread) > 5, spread
                if stage.startswith("names-"):
                    page.screenshot(path=target / f"{stage}-{name}.png")
                assert media and all(v in [200, 206, 304] for v in media)
                assert not errors, errors
                results[name] = {
                    "samples": count,
                    "media": len(media),
                    "grid": samples,
                    "pixel_stddev": spread,
                    "field": "ground_truth",
                    "errors": errors,
                }
                print(name, count, len(media), spread, flush=True)
            except (AssertionError, TimeoutError, RuntimeError, BrowserError) as exc:
                print("오류", name, str(exc)[:250], errors, len(media), flush=True)
                results[name] = {"failure": str(exc)[:300], "errors": errors}
            finally:
                page.close()
                (target / f"{stage}.json").write_text(json.dumps(results, indent=2))
        browser.close()
        assert len(results) == 17 and all("failure" not in r for r in results.values())


if __name__ == "__main__":
    main()
