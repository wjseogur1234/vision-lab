import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path as P

from PIL import Image

root = P("outputs/inventory/recovery-b2242be")
out = root / "snapshot" / "data" / "raw"


def main():
    out.mkdir(exist_ok=True, parents=True)
    names = set()
    for path in P("data/processed").glob("*/*/manifest.csv"):
        for r in csv.DictReader(path.open(encoding="utf-8-sig")):
            name = r["file_name"]
            if name.startswith(("101.", "110.")):
                names.add(name)

    def copy(name):
        src = P("data/raw") / name
        dst = out / name
        if not src.is_file():
            return [name, "누락", 0, 0, 0]
        assert ".." not in P(name).parts
        dst.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        if not dst.exists():
            tmp = dst.with_suffix(".copy")
            with src.open("rb") as f, tmp.open("wb") as g:
                while b := f.read(1048576):
                    g.write(b)
                    h.update(b)
            tmp.replace(dst)
        else:
            with src.open("rb") as f:
                h = hashlib.file_digest(f, "sha256")
        with dst.open("rb") as g:
            assert hashlib.file_digest(g, "sha256").digest() == h.digest()
        with Image.open(dst) as im:
            size = im.size
        return [name, h.hexdigest(), *size, dst.stat().st_size]

    print("원본 참조", len(names), flush=True)
    with (root / "external.csv").open("x", newline="") as f, ThreadPoolExecutor(3) as pool:
        w = csv.writer(f)
        w.writerow(["file_name", "sha256", "width", "height", "bytes"])
        for i, r in enumerate(pool.map(copy, sorted(names))):
            w.writerow(r)
            if i % 5000 == 0:
                print(i, flush=True)
                f.flush()
    print("외부 원본 참조 복원 완료")


if __name__ == "__main__":
    main()
